"""Decode rounds of the multi-request runtime.

A round advances every running request (lane) by one verification window. It is a short chain
of captured CUDA graphs:

* front: the drafter and the shallow stage on one 16-row block per lane, and the shallow
  verdict on every block. Waiting prompts ride in the same shallow execution as extra
  sequences (the slab), so admitting a request costs rows in stages that run anyway.
* extend, at most `depth - 1` times: when at least half of the lanes have `MIN_MATCH` or more
  matched drafts in their last block, every lane that can use one gets another block, drafted
  from its own shallow boundary and shallow-verified.
* finish: one full-depth stage over every block of the round (and the slab). It walks each
  lane's chain and commits the verified tokens.

The host reads one integer between two graphs: how many lanes are at the gate.
"""

from collections import Counter
import atexit
import json
import logging
import os
import time
import types

import torch
import triton
import triton.language as tl
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

from . import BLOCK_WIDTH, MIN_MATCH, sampling
from .chain import ChainStage, adopt_chain, walk_chain
from .packed import Stage, verify_packed

logger = logging.getLogger(__name__)

# Rows of the prompt slabs a graph is captured for; a prompt batch takes the smallest that holds it.
SLABS = (128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 2048)
# Prompts one slab can hold.
SLAB_SEQS = 6
# Lane counts a round is captured for; fewer lanes are padded on the padding request.
LANES = (1, 2, 4, 8, 12, 16)
MAX_DEPTH = 4


def round_depth():
    """Blocks a round may chain per lane. LOOPMAX_BLOCKS=1 turns hierarchical verification off."""
    depth = int(os.environ.get("LOOPMAX_BLOCKS", "2"))
    if not 1 <= depth <= MAX_DEPTH:
        raise ValueError(f"LOOPMAX_BLOCKS must be between 1 and {MAX_DEPTH}")
    return depth


@triton.jit
def _gate(candidates, predictions, eos, packet, num_stops: tl.constexpr):
    """Per lane: matched drafts, the shallow stage's token after them, and whether that token stops."""
    lane = tl.program_id(0)
    i = tl.arange(0, 16)
    token = tl.load(predictions + lane * 16 + i)
    candidate = tl.load(candidates + lane * 15 + i, i < 15, other=-1)
    stop_ids = tl.load(eos + lane * num_stops + tl.arange(0, num_stops))
    stopped = tl.sum((token[:, None] == stop_ids[None, :]).to(tl.int32), axis=1) != 0
    match = (i < 15) & (candidate == token)
    first = tl.min(tl.where(stopped | (~match), i, 16), axis=0)
    tl.store(packet + lane * 3, first + tl.sum(((i == first) & match).to(tl.int32), axis=0))
    tl.store(packet + lane * 3 + 1, tl.sum(tl.where(i == first, token, 0), axis=0))
    tl.store(packet + lane * 3 + 2, tl.sum(((i == first) & stopped).to(tl.int32), axis=0))


@torch.inference_mode()
def capture(rt, body, pool):
    """Warm up and capture `body` on a private stream; returns the graph and the body's outputs."""
    backend, device = rt.backend, rt.device
    previous = backend.forward_metadata
    if rt.sampling is None:
        stream = torch.cuda.Stream(device=device)
    else:
        # One capture stream for every graph: the caching allocator reuses a freed pool block only for the stream that
        # allocated it, so with a fresh stream per capture each sampled round graph kept its own copy of the [rows, V]
        # law temporaries (about 3.4 GiB at 64 lanes; measured, LOOPMAX_DEBUG_MEM).
        stream = rt.sampling.capture_stream
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            body()
            stream.synchronize()
            if rt.sampling is not None:
                # The eager warm-up's [rows, V] sampling temporaries would stay cached outside the graph pool.
                torch.cuda.empty_cache()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=pool):
                out = body()
    finally:
        current.wait_stream(stream)
        backend.forward_metadata = previous
    return graph, out


class Slab:
    """Prompt rows of up to `seqs` waiting requests, and one filler sequence on the padding request."""

    def __init__(self, rt, rows, seqs):
        self.rows, self.seqs = rows, seqs
        self.filler = [1] * seqs + [rows - seqs]
        self.ids = torch.zeros(rows, dtype=torch.long, device=rt.device)
        self.req_rows = torch.zeros(seqs + 1, dtype=torch.long, device=rt.device)
        self.widths = torch.tensor(self.filler, dtype=torch.int32, device=rt.device)

    def load(self, ids, rows, widths):
        self.ids.copy_(ids)
        self.req_rows.copy_(rows)
        self.widths.copy_(widths)

    def write(self, stage, blocks):
        """Place the slab's sequences after `blocks` 16-row sequences of a stage."""
        stage.rows[blocks:].copy_(self.req_rows)
        stage.widths[blocks:].copy_(self.widths)
        stage.set_widths()
        stage.batch.input_ids[blocks * BLOCK_WIDTH:].copy_(self.ids)

    def last_rows(self, stage, blocks):
        """The last prompt row of each slab sequence: it predicts that request's first token."""
        return (stage.cu[blocks + 1:blocks + 1 + self.seqs] - 1).long()

    def first_tokens(self, rt, stage, hidden, blocks):
        last = self.last_rows(stage, blocks)
        ids, rows = stage.batch.input_ids.index_select(0, last), hidden.index_select(0, last)
        if sampling.enabled():
            # Sampling: the logits of each prompt's last row; the worker draws the first tokens.
            return rt.logits(stage.batch, ids, rows).float()
        return rt.project_rows(stage.batch, ids, rows)


class Prefill:
    """Prompts alone: a slab through both stages in one graph."""

    def __init__(self, rt, rows, seqs, pool):
        self.runtime = rt
        self.slab = Slab(rt, rows, seqs)
        self.stage = Stage(rt, self.slab.filler, max_width=rows)
        self.graph, self.tokens = capture(rt, self._forward, pool)

    def _forward(self):
        rt, slab, stage = self.runtime, self.slab, self.stage
        slab.write(stage, 0)
        stage.bind()
        with stage.active():
            carried, _ = rt.forward_stage(stage.batch, None, False)
            hidden, _ = rt.forward_stage(stage.batch, carried, False)
            return slab.first_tokens(rt, stage, hidden, 0)


def slab_layout(rt, slabs, seqs, ids, rows, lens):
    """Smallest slab holding complete prompts of `lens` rows: (slab, padded ids, rows, widths), or None."""
    total, count = sum(lens), len(lens)
    spare = seqs - count
    slab = next((s for s in slabs if s >= total + spare + 1), None) if spare >= 0 else None
    if slab is None:
        return None
    widths = list(lens) + [1] * spare + [slab - total - spare]
    return (slab, torch.nn.functional.pad(ids, (0, slab - total)),
            torch.nn.functional.pad(rows, (0, seqs + 1 - count)), rt._tensor(widths, torch.int32))


class Round:
    """The graphs of one round shape: `size` lanes, a slab of `slab_rows` prompt rows, `stop_width` stop IDs."""

    @torch.inference_mode()
    def __init__(self, rt, depth, size, slab_rows, stop_width, pool):
        self.runtime, self.depth, self.size, self.num_stops = rt, depth, size, stop_width
        n, device, levels = size, rt.device, depth - 1
        # Inputs of a round. The graphs keep reading these addresses whichever requests run.
        self.anchors = torch.zeros(n, dtype=torch.long, device=device)
        self.rows = torch.zeros(n, dtype=torch.long, device=device)
        self.visible = torch.zeros(n, dtype=torch.int32, device=device)
        self.eos = torch.full((n, stop_width), -1, dtype=torch.int32, device=device)
        self.limit = torch.full((n,), BLOCK_WIDTH, dtype=torch.int32, device=device)  # rows of the first block
        self.room = torch.full((n,), depth, dtype=torch.int32, device=device)  # blocks a lane may chain
        self.lane_ids = torch.arange(n, device=device)
        # The shallow verdict per level: matched drafts, the boundary token, whether the lane may go on.
        self.match = torch.zeros((depth, n), dtype=torch.int32, device=device)
        self.anchor = torch.zeros((depth, n), dtype=torch.long, device=device)
        self.open = torch.zeros((depth, n), dtype=torch.bool, device=device)
        self.gated = torch.zeros(depth, dtype=torch.int32, device=device)  # lanes at the gate, read by the host
        # Logical end of the rows each block keeps, and the slots it leaves unused after them.
        self.cut = torch.full((levels, n), rt.context, dtype=torch.int32, device=device)
        self.gap = torch.zeros((levels, n), dtype=torch.int32, device=device)
        self.sampled = rt.sampling is not None
        if self.sampled:
            sm = rt.sampling
            self.sp = sampling.Params(torch.ones(n, device=device), torch.ones(n, dtype=torch.long, device=device),
                                      torch.ones(n, device=device), torch.ones(n, dtype=torch.bool, device=device))
            self.rng = torch.zeros((n, depth * sampling.BLOCK_UNIFORMS + depth * BLOCK_WIDTH + 1), device=device)
            self.laws = sm.laws                      # [MAX_DEPTH, cap, 16, V], shared by every round
            self.law_rows = sm.laws.view(-1, sm.laws.shape[-1])
            self.errors = sm.errors
            self.count0 = torch.zeros(n, dtype=torch.long, device=device)
            # The sampled verdict per level (the chain of a lane's proposals is built from these).
            self.s_matched = torch.zeros((depth, n), dtype=torch.long, device=device)
            self.s_extra = torch.zeros((depth, n), dtype=torch.long, device=device)
            self.s_has_extra = torch.zeros((depth, n), dtype=torch.bool, device=device)
            self.row_lane = ((torch.arange(n * depth * BLOCK_WIDTH, device=device) // BLOCK_WIDTH) % n)
            # LOOPMAX_CHECK=1: the verification logits of every lane row and the row behind each emitted token.
            self.check = os.environ.get("LOOPMAX_CHECK") == "1"
            if self.check:
                self.check_logits = torch.zeros((n * depth * BLOCK_WIDTH, sm.laws.shape[-1]), device=device)
                self.check_rows = torch.zeros((n, depth * BLOCK_WIDTH + 1), dtype=torch.long, device=device)
        self.slab = Slab(rt, slab_rows, SLAB_SEQS) if slab_rows else None
        filler = self.slab.filler if self.slab else []
        max_width = max(slab_rows, BLOCK_WIDTH) if self.slab else None
        self.first = Stage(rt, [BLOCK_WIDTH] * n + filler, max_width)
        self.stages = {level: ChainStage(rt, [BLOCK_WIDTH] * n, levels) for level in range(1, depth)}
        self.deeps = {level: ChainStage(rt, [BLOCK_WIDTH] * n * (level + 1) + filler, levels, max_width)
                      for level in range(1, depth)}
        self.front, self.state = capture(rt, self._front, pool)
        # Capturing records the front without running it. Replay it once so the graphs that
        # follow warm up on real verdicts instead of uninitialized graph memory.
        self.front.replay()
        self.extends, self.carried = {}, {}
        self.finishes = {0: capture(rt, self._finish_first, pool)}
        for level in range(1, depth):
            self.extends[level], self.carried[level] = capture(rt, lambda: self._extend(level), pool)
            self.finishes[level] = capture(rt, lambda: self._finish(level), pool)

    def load(self, anchors, rows, lengths, eos, limit, room, params=None):
        self.anchors.copy_(anchors)
        self.rows.copy_(rows)
        self.visible.copy_(lengths)
        self.eos.copy_(eos)
        self.limit.copy_(limit)
        self.room.copy_(room)
        if self.sampled:
            temperature, top_k, top_p = params
            self.sp.temperature.copy_(temperature)
            self.sp.top_k.copy_(top_k)
            self.sp.top_p.copy_(top_p)
            torch.eq(top_k, 1, out=self.sp.greedy)
            self.rng.uniform_()

    def _verdict(self, level, candidates, shallow, has):
        """Record the shallow stage's verdict on one level's blocks; `has` marks lanes that have one."""
        n = self.size
        packet = torch.empty((n, 3), dtype=torch.int32, device=self.runtime.device)
        _gate[(n,)](candidates, shallow, self.eos, packet, self.num_stops, num_warps=1)
        match, anchor, stop = packet.unbind(1)
        usable = (stop == 0) & (self.room > level + 1)
        if has is not None:
            usable = usable & has
            match = torch.where(has, match, 0)
        self.match[level].copy_(match)
        self.anchor[level].copy_(anchor)
        self.open[level].copy_(usable)
        if level + 1 < self.depth:
            keep = match + 1
            self.cut[level].copy_((self.visible if level == 0 else self.cut[level - 1]) + keep)
            self.gap[level].copy_(BLOCK_WIDTH - keep)
        self.gated[level].copy_((usable & (match >= MIN_MATCH)).sum())

    def _verdict_sampled(self, level, candidates, d, shallow_logits, has):
        """`_verdict` for sampling: greedy lanes keep the greedy verdict, sampled lanes the gate of runtime.sampling."""
        n, rt = self.size, self.runtime
        predictions = shallow_logits.argmax(-1)
        packet = torch.empty((n, 3), dtype=torch.int32, device=rt.device)
        _gate[(n,)](candidates, predictions, self.eos, packet, self.num_stops, num_warps=1)
        g_match, g_anchor, g_stop = packet.unbind(1)
        s = self.sp.law(shallow_logits, self.row_lane[:n * BLOCK_WIDTH]).view(n, BLOCK_WIDTH, -1)
        count = (self.limit - 1).long() if level == 0 else self.count0 + BLOCK_WIDTH - 1
        uniforms = self.rng[:, level * sampling.BLOCK_UNIFORMS:(level + 1) * sampling.BLOCK_UNIFORMS]
        v = sampling.gate(candidates, d, s, count, self.eos.long(), uniforms, self.sp, self.errors, has)
        greedy = self.sp.greedy
        sampling.block_laws(d, s, v["shallow"], out=self.laws[level, :n])
        match = torch.where(greedy, g_match, v["matched"].int())
        anchor = torch.where(greedy, g_anchor.long(), v["extra"])
        stop = torch.where(greedy, g_stop != 0, v["stop"])
        # A sampled lane extends only after its gate passed (PLAN_v2 B4).
        usable = ~stop & (self.room > level + 1) & (greedy | v["passed"])
        if has is not None:
            usable = usable & has
            match = torch.where(has, match, 0)
        self.s_matched[level].copy_(v["matched"])
        self.s_extra[level].copy_(v["extra"])
        self.s_has_extra[level].copy_(v["has_extra"] & ~greedy & (True if has is None else has))
        self.match[level].copy_(match)
        self.anchor[level].copy_(anchor)
        self.open[level].copy_(usable)
        if level + 1 < self.depth:
            keep = match + 1
            self.cut[level].copy_((self.visible if level == 0 else self.cut[level - 1]) + keep)
            self.gap[level].copy_(BLOCK_WIDTH - keep)
        self.gated[level].copy_((usable & (match >= MIN_MATCH)).sum())

    def _draft_sampled(self, level, anchors, pages, visible, committed, active=None):
        logits = self.runtime.drafter.propose_blocks(anchors, pages, visible, committed, return_logits=True)
        uniforms = self.rng[:, level * sampling.BLOCK_UNIFORMS:level * sampling.BLOCK_UNIFORMS + BLOCK_WIDTH - 1]
        return sampling.draft(logits, self.sp, uniforms, self.errors, active)

    def _shallow_logits(self, batch, ids, carried, rows):
        """Logits of the first `rows` rows in the 256-row groups `project_rows` uses (same BF16 head shapes)."""
        rt = self.runtime
        return torch.cat([rt.logits(batch, ids[lo:min(rows, lo + 256)], carried[lo:min(rows, lo + 256)])
                          for lo in range(0, rows, 256)])

    # ---- front: the drafter and the shallow stage on every lane's first block (and the slab)
    def _front(self):
        rt, n, slab, first = self.runtime, self.size, self.slab, self.first
        rows16 = n * BLOCK_WIDTH
        first.rows[:n].copy_(self.rows)
        first.prefix[:n].copy_(self.visible)
        if slab:
            slab.write(first, n)
        first.bind()
        ids = first.batch.input_ids
        with first.active():
            if self.sampled:
                candidates, d = self._draft_sampled(0, self.anchors, first.pages[:n], self.visible, self.visible)
                if self.depth == 1:
                    # No gate: every candidate is a RAW proposal with its drafter law.
                    self.laws[0, :n, :BLOCK_WIDTH - 1].copy_(d)
            else:
                candidates = rt.drafter.propose_blocks(self.anchors, first.pages[:n], self.visible, self.visible)
            block = ids[:rows16].view(n, BLOCK_WIDTH)
            block[:, 0].copy_(self.anchors)
            block[:, 1:].copy_(candidates)
            carried, _ = rt.forward_stage(first.batch, None, False)
            if self.depth > 1:
                if self.sampled:
                    self._verdict_sampled(0, candidates, d, self._shallow_logits(first.batch, ids, carried, rows16),
                                          None)
                else:
                    self._verdict(0, candidates, rt.project_rows(first.batch, ids[:rows16], carried[:rows16]), None)
        return ids, carried

    # ---- a further level: draft from each lane's shallow boundary, then the shallow stage on the new blocks
    def _extend(self, level):
        rt, n = self.runtime, self.size
        stage = self.stages[level]
        ok = self.open[level - 1]
        # A block its lane cannot use is parked on the padding request (row zero).
        prefix = torch.where(ok, self.cut[level - 1], 0)
        committed = torch.where(ok, self.visible, 0)
        stage.rows.copy_(torch.where(ok, self.rows, 0))
        stage.prefix.copy_(prefix)
        stage.cuts[:level].copy_(torch.where(ok, self.cut[:level], rt.context))
        stage.gaps[:level].copy_(torch.where(ok, self.gap[:level], 0))
        stage.bind()
        anchor = self.anchor[level - 1]
        with stage.active():
            if self.sampled:
                candidates, d = self._draft_sampled(level, anchor, stage.pages, prefix, committed, ok)
            else:
                candidates = rt.drafter.propose_blocks(anchor, stage.pages, prefix, committed)
            block = stage.batch.input_ids.view(n, BLOCK_WIDTH)
            block[:, 0].copy_(anchor)
            block[:, 1:].copy_(candidates)
            carried, shallow = rt.forward_stage(stage.batch, None, not self.sampled)
            if self.sampled:
                logits = self._shallow_logits(stage.batch, stage.batch.input_ids, carried, n * BLOCK_WIDTH)
        if self.sampled:
            self._verdict_sampled(level, candidates, d, logits, ok)
        else:
            self._verdict(level, candidates, shallow, ok)
        return carried

    # ---- finish: the full stage over every block, the walk along each lane's chain
    def _finish_first(self):
        """A round that stopped after its first blocks."""
        rt, n, slab, first = self.runtime, self.size, self.slab, self.first
        rows16 = n * BLOCK_WIDTH
        ids, carried = self.state
        with first.active():
            hidden, _ = rt.forward_stage(first.batch, carried, False)
            if self.sampled:
                sampled, predictions = self._verify_sampled(first.batch, ids, hidden, (self.lane_ids * BLOCK_WIDTH)[None])
            else:
                predictions = rt.project_rows(first.batch, ids[:rows16], hidden[:rows16])
            out = verify_packed(ids[:rows16], predictions, first.batch.extend_start_loc[:n], self.limit,
                                None, self.anchors, self.visible, BLOCK_WIDTH)
            out = (*out, self.limit - 1)
            tail = ()
            if self.sampled:
                out, info = self._select(out, sampled, torch.ones_like(self.limit))
                tail = (info,)
            if slab:
                return (*out, slab.first_tokens(rt, first, hidden, n), *tail)
        return (*out, *tail)

    def _finish(self, levels):
        """A round with `levels` further levels: the full stage on all of its blocks, then the walk."""
        rt, n, slab = self.runtime, self.size, self.slab
        depth, deep = levels + 1, self.deeps[levels]
        rows16, blocks = n * BLOCK_WIDTH, n * depth
        lane_rows = blocks * BLOCK_WIDTH
        first_ids, first_carried = self.state
        ids = deep.batch.input_ids
        deep.rows[:n].copy_(self.rows)
        deep.prefix[:n].copy_(self.visible)
        ids[:rows16].copy_(first_ids[:rows16])
        parts = [first_carried[:rows16]]
        starts = [(self.lane_ids * BLOCK_WIDTH).int()]
        for level in range(1, depth):
            stage, lo = self.stages[level], level * n
            deep.rows[lo:lo + n].copy_(stage.rows)
            deep.prefix[lo:lo + n].copy_(stage.prefix)
            deep.cuts[:, lo:lo + n].copy_(stage.cuts)
            deep.gaps[:, lo:lo + n].copy_(stage.gaps)
            ids[lo * BLOCK_WIDTH:(lo + n) * BLOCK_WIDTH].copy_(stage.batch.input_ids)
            parts.append(self.carried[level])
            # First row of the lane's block at this level, or -1 where it has none.
            starts.append(torch.where(self.open[level - 1], (lo + self.lane_ids) * BLOCK_WIDTH, -1).int())
        if slab:
            slab.write(deep, blocks)
            parts.append(first_carried[rows16:])
        deep.bind()
        with deep.active():
            hidden, _ = rt.forward_stage(deep.batch, torch.cat(parts), False)
            starts = torch.stack(starts)
            if self.sampled:
                sampled, predictions = self._verify_sampled(deep.batch, ids, hidden, starts)
            else:
                predictions = rt.project_rows(deep.batch, ids[:lane_rows], hidden[:lane_rows])
            out = walk_chain(ids, predictions, starts, self.match, self.limit, self.visible, depth)
            used = out[-1]
            out = out[:5]
            tail = ()
            if self.sampled:
                used = torch.where(self.sp.greedy, used, sampled["used"].to(used.dtype))
                out, info = self._select(out, sampled, used)
                tail = (info,)
            adopt_chain(rt.table, self.rows, self.visible, self.match, used, depth)
            if slab:
                return (*out, slab.first_tokens(rt, deep, hidden, blocks), *tail)
        return (*out, *tail)

    # ---- sampling: the chain of each sampled lane, verified by rejection sampling
    def _verify_sampled(self, batch, ids, hidden, starts):
        """Verify every lane's chain over the blocks of `starts` [depth, n]; greedy lanes' results are unused.

        Returns the sampled lanes' (output, accepted, anchors, next lengths, proposals, blocks entered, accepted
        proposals, whether the last emitted token is a terminal extra) and the argmax of every lane row.
        """
        rt, n = self.runtime, self.size
        depth = starts.shape[0]
        rows = n * depth * BLOCK_WIDTH
        if self.depth == 1:
            levels = [dict(matched=(self.limit - 1).long(), has_extra=torch.zeros_like(self.sp.greedy),
                           extra=self.anchors)]
        else:
            levels = [dict(matched=self.s_matched[level], has_extra=self.s_has_extra[level], extra=self.s_extra[level])
                      for level in range(depth)]
        chain = sampling.round_chain(levels, starts, ids, self.laws.shape[1])
        uniforms = self.rng[:, self.depth * sampling.BLOCK_UNIFORMS:]

        def row_logits(lo, hi):
            logits = rt.logits(batch, ids[lo:hi], hidden[lo:hi])
            if self.check:
                self.check_logits[lo:hi].copy_(logits)
            return logits

        out, emitted, count, predictions = sampling.verify(
            chain, row_logits, rows, self.row_lane, self.sp, self.law_rows, uniforms, self.errors)
        if self.check:
            lanes = self.lane_ids
            final = torch.where(count < chain.length, chain.rows[lanes, count.clamp(max=chain.rows.shape[1] - 1)],
                                chain.bonus)
            emitted_rows = torch.cat((chain.rows, chain.rows[:, :1]), 1)
            slot = torch.arange(emitted_rows.shape[1], device=rt.device)[None, :]
            emitted_rows = torch.where(slot == count[:, None], final[:, None], emitted_rows)
            self.check_rows[:, :emitted_rows.shape[1]].copy_(emitted_rows)
        width = depth * BLOCK_WIDTH
        result = dict(
            output=out[:, :width], accepted=emitted, anchors=out.gather(1, (emitted - 1)[:, None]).squeeze(1),
            next_lengths=self.visible + emitted, proposals=chain.length,
            used=sampling.round_blocks_entered(levels, starts, count), count=count,
            final_draft=(chain.bonus < 0) & (count == chain.length), terminal=chain.bonus < 0)
        return result, predictions

    def _select(self, greedy, sampled, used):
        """Per lane: the greedy path's results for greedy lanes, the sampled ones otherwise; and the accounting info
        [n, 5]: accepted proposals, whether the last emitted token is one, proposals, blocks entered, whether the
        chain ended with a terminal proposal."""
        g = self.sp.greedy
        output, accepted, anchors, next_lengths, caps = greedy
        output = torch.where(g[:, None], output, sampled["output"].to(output.dtype))
        accepted_s = sampled["accepted"].to(accepted.dtype)
        info = torch.stack((torch.where(g, accepted.long() - 1, sampled["count"]),
                            (sampled["final_draft"] & ~g).long(),
                            torch.where(g, caps.long(), sampled["proposals"]),
                            used.long(), (sampled["terminal"] & ~g).long()), 1)
        accepted = torch.where(g, accepted, accepted_s)
        anchors = torch.where(g, anchors, sampled["anchors"].to(anchors.dtype))
        next_lengths = torch.where(g, next_lengths, sampled["next_lengths"].to(next_lengths.dtype))
        caps = torch.where(g, caps, sampled["proposals"].to(caps.dtype))
        return (output, accepted, anchors, next_lengths, caps), info


class RoundCache:
    """Select, prewarm and replay round graphs; fuse waiting prompts into a running round."""

    def __init__(self, rt):
        self.runtime = rt
        self.cap = rt.target.runner.server_args.max_running_requests
        self.depth = round_depth()
        self.slabs = [rows for rows in SLABS if rows + 2 * BLOCK_WIDTH <= rt.context]
        # A round fused with a prefill pads to one of two lane counts, so slabs multiply few graphs.
        self.fused_sizes = sorted({max(1, self.cap // 2), self.cap})
        self.check = os.environ.get("LOOPMAX_CHECK") == "1"
        self.extend_any = os.environ.get("LOOPMAX_DEBUG_EXTEND_ANY") == "1"
        self.debug_mem = os.environ.get("LOOPMAX_DEBUG_MEM") == "1"
        if self.extend_any and not sampling.enabled():
            raise ValueError("LOOPMAX_DEBUG_EXTEND_ANY=1 is a sampling test policy")
        self.graphs, self.prefills = {}, {}
        self.pool = torch.cuda.graph_pool_handle()
        self.counters = Counter()
        if sampling.enabled():
            # Shared by every round: the proposal laws of each level's blocks, the error flag, and pinned host
            # slots for each round's accounting (copied with the result SGLang copies anyway).
            vocab = rt.target.model.config.vocab_size
            sampling.enable_draw_debug(vocab, rt.device)
            rt.sampling = types.SimpleNamespace(
                laws=torch.zeros((self.depth, self.cap, BLOCK_WIDTH, vocab), dtype=torch.float32, device=rt.device),
                errors=torch.zeros(1, dtype=torch.int32, device=rt.device),
                capture_stream=torch.cuda.Stream(device=rt.device))
            self.host = [torch.zeros((max(self.cap, 64), 6), dtype=torch.long, pin_memory=True) for _ in range(4)]
            self.host_turn = 0
            atexit.register(lambda: logger.info("loopmax_counters_final %s", json.dumps(dict(self.counters))))

    def _size(self, lanes):
        return min(self.cap, next((size for size in LANES if size >= lanes), lanes))

    def _free(self):
        return torch.cuda.mem_get_info(self.runtime.device)[0] >= (5 << 30)

    def _entry(self, size, slab, stop_width):
        key = size, slab, stop_width
        entry = self.graphs.get(key)
        if entry is None:
            if len(self.graphs) >= 160:
                self.counters["round_graph_refused_limit"] += 1
            elif not self._free():
                self.counters["round_graph_refused_memory"] += 1
            else:
                before = torch.cuda.mem_get_info(self.runtime.device)[0]
                entry = self.graphs[key] = Round(self.runtime, self.depth, size, slab, stop_width, self.pool)
                if self.debug_mem:
                    after = torch.cuda.mem_get_info(self.runtime.device)[0]
                    logger.info("loopmax_capture_mem round=%s used_mib=%.0f free_mib=%.0f reserved_mib=%.0f", key,
                                (before - after) / 2**20, after / 2**20, torch.cuda.memory_reserved() / 2**20)
        return entry

    def _prefill_entry(self, slab):
        entry = self.prefills.get(slab)
        if entry is None:
            if not self._free():
                self.counters["prefill_graph_refused_memory"] += 1
            else:
                entry = self.prefills[slab] = Prefill(self.runtime, slab, SLAB_SEQS, self.pool)
        return entry

    def publish(self, info):
        """Copy a step's per-lane info [n, 5] and the error flag (worker.INFO columns) to a pinned host slot in one
        contiguous transfer, without waiting."""
        errors = self.runtime.sampling.errors
        n = info.shape[0]
        slot = self.host[self.host_turn]
        if n > slot.shape[0]:
            self.host = [torch.zeros((n, 6), dtype=torch.long, pin_memory=True) for _ in range(4)]
            slot = self.host[self.host_turn]
        self.host_turn = (self.host_turn + 1) % len(self.host)
        packed = torch.cat((info.long(), errors.long().expand(n, 1)), 1)
        slot[:n].copy_(packed, non_blocking=True)
        # The flag is never cleared: a device error stops the server at the next published step, including one set
        # by a round whose result is discarded (a dropped fused round) or by an abandoned prefetch.
        return slot[:n]

    def prewarm(self):
        start = time.perf_counter()
        sizes = sorted({self._size(n) for n in range(1, self.cap + 1)}, reverse=True)
        for slab in (0, *self.slabs):
            for size in (sizes if not slab else sorted(self.fused_sizes, reverse=True)):
                self._entry(size, slab, 8)
        for slab in self.slabs:
            self._prefill_entry(slab)
        logger.info("Captured %d LoopMax round graphs and %d prefill graphs in %.1f s (up to %d blocks per round)",
                    len(self.graphs), len(self.prefills), time.perf_counter() - start, self.depth)
        logger.info("loopmax_capture %s", json.dumps(dict(
            sampling=self.runtime.sampling is not None, rounds=sorted(map(list, self.graphs)),
            prefills=sorted(self.prefills), refused=dict(self.counters), free_bytes=torch.cuda.mem_get_info()[0])))

    def _layout(self, prompt):
        if any(prompt.prefix_lens):
            return None
        return slab_layout(self.runtime, self.slabs, SLAB_SEQS, prompt.input_ids, prompt.req_pool_indices,
                           list(prompt.extend_lens))

    @torch.inference_mode()
    def prefill(self, prompt):
        """First tokens of prompts that arrive while no request is decoding, or None."""
        layout = self._layout(prompt)
        entry = self._prefill_entry(layout[0]) if layout else None
        if entry is None:
            return None
        entry.slab.load(*layout[1:])
        entry.graph.replay()
        return entry.tokens[:len(prompt.extend_lens)].clone()

    @torch.inference_mode()
    def run(self, batch, prefixes, remaining, stops, reserve, prompt=None, params=None):
        """One round of the running requests, with the waiting `prompt` batch in its slab if given.

        Returns None when no round can run as it is (the caller falls back to the eager path),
        otherwise (ids, accepted, anchors, lengths, proposals, stats) and, with a prompt, the
        prompts' first tokens.
        """
        n, rt = len(prefixes), self.runtime
        # Counters (logging only): attempts and the reason of every None, per eligible opportunity (PLAN_v3 J).
        kind = "fused" if prompt is not None else "round"
        self.counters[f"{kind}_attempts"] += 1
        stop_width = max(8, triton.next_power_of_2(max(1, max(map(len, stops)))))
        if n < 1 or min(remaining) < 1 or max(prefixes) + BLOCK_WIDTH > rt.context or stop_width > 32:
            self.counters[f"{kind}_declined_shape"] += 1
            return None
        layout = self._layout(prompt) if prompt is not None else None
        if prompt is not None and layout is None:
            self.counters["fused_declined_layout"] += 1
            return None
        # Blocks each lane may chain: every one needs sixteen KV slots and sixteen tokens of budget.
        depths = [max(1, min(self.depth, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]
        need = [i for i, (p, req) in enumerate(zip(prefixes, batch.reqs))
                if req.kv.kv_allocated_len < p + depths[i] * BLOCK_WIDTH]
        if need:
            # A lane with fewer than sixteen tokens left still binds a whole block. The rows past
            # its budget are scratch slots of its own and are never committed.
            self.counters["reserve_attempts"] += 1
            try:
                reserve(need, [prefixes[i] + max(BLOCK_WIDTH, min(128, remaining[i])) for i in need], round_up=False)
            except (RuntimeError, ValueError):
                self.counters["reserve_fallbacks"] += 1
                return None
        size = next(s for s in self.fused_sizes if s >= n) if layout else self._size(n)
        entry = self._entry(size, layout[0] if layout else 0, stop_width)
        if entry is None:
            self.counters[f"{kind}_declined_no_graph"] += 1
            return None
        pad = size - n
        anchors, rows, lengths = batch.spec_info.bonus_tokens.reshape(n), batch.req_pool_indices, batch.seq_lens
        if pad:
            # Row zero is SGLang's reserved padding request; its slots map to the KV sink.
            anchors, rows, lengths = (torch.nn.functional.pad(t, (0, pad)) for t in (anchors, rows, lengths))
        eos = rt._tensor([list(s) + [-1] * (stop_width - len(s)) for s in stops] + [[-1] * stop_width] * pad)
        budget = rt._tensor([[min(BLOCK_WIDTH, r) for r in remaining] + [BLOCK_WIDTH] * pad, depths + [1] * pad],
                            torch.int32)
        sampled = rt.sampling is not None
        if sampled:
            # Per-lane (temperature, top_k, top_p); padding lanes are greedy.
            values = rt._tensor([[p[0] for p in params] + [1.0] * pad, [p[2] for p in params] + [1.0] * pad],
                                torch.float32)
            top_k = rt._tensor([p[1] for p in params] + [1] * pad)
        entry.load(anchors, rows, lengths, eos, budget[0], budget[1],
                   (values[0], top_k, values[1]) if sampled else None)
        if layout:
            entry.slab.load(*layout[1:])
        entry.front.replay()
        levels = 0
        for level in range(1, max(depths)):
            # One small readback per level: the round goes deeper when half of its lanes are at the gate.
            gated = int(entry.gated[level - 1])
            # LOOPMAX_DEBUG_EXTEND_ANY=1 (sampling tests only): extend whenever a lane is at the gate. Like the
            # half-lanes rule, the decision depends on gate outcomes only, so the output law is unchanged.
            if not gated or (2 * gated < n and not self.extend_any):
                break
            entry.extends[level].replay()
            levels = level
        graph, out = entry.finishes[levels]
        graph.replay()
        ids, accepted, next_anchors, next_lengths, proposals = (value[:n].clone() for value in out[:5])
        stats = [Counter(verification_rounds=1, blocks=1 + levels) for _ in range(n)]
        self.counters[f"rounds_{levels + 1}_blocks"] += 1
        dtype = batch.seq_lens.dtype
        result = ids, accepted.to(dtype), next_anchors, next_lengths.to(dtype), proposals, stats
        if sampled:
            # The host reads this with the result: per-lane accounting, the error flag.
            result = (*result, self.publish(out[-1][:n]))
        if self.check:
            self._shadow(batch, prefixes, ids, accepted, levels, entry if sampled else None, params)
        if not layout:
            return result
        return result, out[5][:len(prompt.extend_lens)].clone()

    def _shadow(self, batch, prefixes, ids, counts, levels, entry=None, params=None):
        """Development check (LOOPMAX_CHECK=1): recompute the committed windows in a plain packed EXTEND.

        Every committed token must be the target's greedy token for its row, and the K/V the round
        left in the committed slots must equal the recomputed K/V up to BF16 rounding: a few percent
        of a row's norm at the median, and around its norm for isolated rows of the final loop.
        """
        rt, n, c = self.runtime, len(prefixes), self.counters
        lens = counts.tolist()
        anchors = batch.spec_info.bonus_tokens.reshape(n)
        tokens = torch.cat([torch.cat((anchors[i:i + 1], ids[i, :lens[i] - 1])) for i in range(n)])
        packed = rt._batch(tokens, batch.req_pool_indices, prefixes, lens)
        pool = rt.backend.token_to_kv_pool
        planes, slots = rt.target.model.check_planes, packed.out_cache_loc
        before = [tuple(t[slots].float() for t in pool.get_kv_buffer(plane)) for plane in planes]
        # Sampling: the round's own K/V is put back afterwards, so later rounds test the engine's state (PLAN_v3 G).
        saved = sampling.save_kv(pool, slots) if entry is not None else None
        with forward_context(ForwardContext(attn_backend=rt.backend), forward_batch=packed):
            rt.backend.init_forward_metadata(packed)
            carried, _ = rt.forward_stage(packed, None, False)
            final, predictions = rt.forward_stage(packed, carried, True)
        expected = torch.cat([ids[i, :lens[i]] for i in range(n)])
        if entry is not None:
            self._shadow_sampled(entry, params, packed, tokens, final, expected, lens)
            greedy_rows = torch.cat([torch.full((lens[i],), params[i][1] == 1, device=rt.device) for i in range(n)])
            predictions = torch.where(greedy_rows, predictions, expected)
        where = (predictions != expected).nonzero().flatten()
        if where.numel():
            # BF16 logits step by 1/16 near 16-32, so a recomputation may break a near tie the other way.
            logits = rt.logits(packed, tokens[where], final[where]).float()
            margins = logits.gather(1, predictions[where, None]) - logits.gather(1, expected[where, None])
            c["shadow_wrong_tokens"] += where.numel()
            c["shadow_wrong_beyond_tie"] += int((margins > 0.25).sum())
        drift = []
        for pair, plane in zip(before, planes):
            for old, new in zip(pair, pool.get_kv_buffer(plane)):
                norm = old.flatten(1).norm(dim=1).clamp_min(1e-6)
                drift.append((old - new[slots].float()).flatten(1).norm(dim=1) / norm)
        drift = torch.cat(drift)
        if saved is not None:
            sampling.restore_kv(pool, slots, saved)
        self.max_drift = max(getattr(self, "max_drift", 0.0), float(drift.max()))
        c["shadow_rounds"] += 1
        c["shadow_deep_rounds"] += int(levels > 0)
        c["shadow_tokens"] += len(expected)
        if where.numel() or c["shadow_rounds"] % 50 == 0:
            logger.info("loopmax_round_shadow rounds=%d deep=%d tokens=%d wrong=%d wrong_beyond_tie=%d "
                        "kv_rel_err median=%.4f max=%.4f", c["shadow_rounds"], c["shadow_deep_rounds"],
                        c["shadow_tokens"], c["shadow_wrong_tokens"], c["shadow_wrong_beyond_tie"],
                        float(drift.median()), self.max_drift)


def _shadow_sampled_rows(self, entry, params, packed, tokens, final, expected, lens):
    """LOOPMAX_CHECK=1 with sampling: compare the round's verification logits with a plain recomputation on every
    committed row of a sampled lane (PLAN_v3 Sec. G): max |logit difference|, sampler-support changes, and whether
    each emitted token has positive probability under the recomputed law."""
    rt, c = self.runtime, self.counters
    n = len(lens)
    shadow = rt.logits(packed, tokens, final).float()
    rows = torch.cat([entry.check_rows[i, :lens[i]] for i in range(n)])
    original = entry.check_logits[rows]
    lane = torch.cat([torch.full((lens[i],), i, dtype=torch.long, device=rt.device) for i in range(n)])
    sampled = torch.tensor([params[i][1] != 1 for i in range(n)], device=rt.device)[lane]
    temperature = torch.tensor([p[0] for p in params], device=rt.device)[lane]
    top_k = torch.tensor([p[1] for p in params], device=rt.device)[lane]
    top_p = torch.tensor([p[2] for p in params], device=rt.device)[lane]
    law_a = sampling.law(original, temperature, top_k, top_p)
    law_b = sampling.law(shadow, temperature, top_k, top_p)
    diff = (original - shadow).abs().amax(-1)
    support = ((law_a > 0) != (law_b > 0)).sum(-1)
    positive = law_b.gather(1, expected[:, None]).squeeze(1) > 0
    original_p = law_a.gather(1, expected[:, None]).squeeze(1)
    m = sampled
    # A zero under the recomputed law with a positive probability under the verifying row's own law is a numerical
    # support change (the recomputation's BF16 logits differ); zero under the verifying row's law would be a bug.
    c["shadow_zero_probability_original"] += int((m & (original_p <= 0)).sum())
    for row in (m & ~positive).nonzero().flatten().tolist()[:4]:
        token = int(expected[row])
        logger.info("loopmax_shadow_zero_prob row=%d token=%d p_verify=%.3e p_shadow=0 logit_verify=%.4f "
                    "logit_shadow=%.4f rank_verify=%d support_verify=%d support_shadow=%d top_p=%.3f", row, token,
                    float(original_p[row]), float(original[row, token]), float(shadow[row, token]),
                    int((original[row] > original[row, token]).sum()), int((law_a[row] > 0).sum()),
                    int((law_b[row] > 0).sum()), float(top_p[row]))
    c["shadow_sampled_rows"] += int(m.sum())
    c["shadow_support_changes"] += int(support[m].sum())
    c["shadow_rows_with_support_change"] += int((support[m] > 0).sum())
    c["shadow_zero_probability_tokens"] += int((~positive[m]).sum())
    self.max_logit_diff = max(getattr(self, "max_logit_diff", 0.0), float(diff[m].max()) if m.any() else 0.0)
    if c["shadow_rounds"] % 50 == 0 or int((~positive[m]).sum()):
        logger.info("loopmax_round_shadow_sampled rows=%d support_changes=%d rows_changed=%d zero_prob=%d "
                    "zero_prob_original=%d max_logit_diff=%.4f", c["shadow_sampled_rows"], c["shadow_support_changes"],
                    c["shadow_rows_with_support_change"], c["shadow_zero_probability_tokens"],
                    c["shadow_zero_probability_original"], self.max_logit_diff)


RoundCache._shadow_sampled = _shadow_sampled_rows


class SoloPrefill:
    """Captured prompt prefill for the single-request worker."""

    def __init__(self, rt):
        self.runtime = rt
        pool = torch.cuda.graph_pool_handle()
        start = time.perf_counter()
        self.graphs = {rows: Prefill(rt, rows, 1, pool) for rows in SLABS if rows + 2 <= rt.context}
        logger.info("Captured %d single-request prefill graphs in %.1f s", len(self.graphs),
                    time.perf_counter() - start)

    @torch.inference_mode()
    def run(self, ids, row):
        """First token of one complete prompt, or None when no slab holds it."""
        rt = self.runtime
        layout = slab_layout(rt, self.graphs, 1, ids, rt._tensor([row]), [ids.numel()])
        if layout is None:
            return None
        entry = self.graphs[layout[0]]
        entry.slab.load(*layout[1:])
        entry.graph.replay()
        return entry.tokens[:1].clone()
