"""Rows of many requests packed into one causal EXTEND per target stage.

Every request keeps its own scheduler-owned KV pages. A packed stage binds each of its
sequences to a request row and a prefix length on the device, so one captured graph serves
whichever requests are running.
"""

from collections import Counter
from contextlib import contextmanager
from itertools import accumulate

import torch
import triton
import triton.language as tl
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionMetadata
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from . import BLOCK_WIDTH, sampling


@triton.jit
def _bind_packed(table, req_rows, prefixes, widths, starts, pages, positions, locations, ends,
                 row_stride: tl.constexpr, context: tl.constexpr, tile: tl.constexpr, q_tile: tl.constexpr):
    """Page table, positions and KV write slots of every sequence, from the scheduler's slot map."""
    lane, chunk = tl.program_id(0), tl.program_id(1)
    row = tl.load(req_rows + lane).to(tl.int64)
    prefix = tl.load(prefixes + lane)
    width = tl.load(widths + lane)
    col = chunk * tile + tl.arange(0, tile)
    physical = tl.load(table + row * row_stride + col, col < prefix + width, 0)
    tl.store(pages + lane * context + col, physical, col < prefix + width)
    if chunk == 0:
        j = tl.arange(0, q_tile)
        slot = tl.load(table + row * row_stride + prefix + j, j < width, 0)
        start = tl.load(starts + lane)
        tl.store(positions + start + j, prefix + j, j < width)
        tl.store(locations + start + j, slot, j < width)
        tl.store(ends + lane, prefix + width)


class Stage:
    """A packed EXTEND with a fixed number of rows, rebound on the device before every replay.

    `rows[i]` is the request row of sequence i and `prefix[i]` the cached rows before it. With
    `max_width`, the sequences' widths may change between replays as well (`widths`, then
    `set_widths`); their sum stays the stage's row count.
    """

    def __init__(self, rt, widths, max_width=None):
        self.rt = rt
        count, device = len(widths), rt.device
        self.batch = rt._batch(torch.zeros(sum(widths), dtype=torch.long, device=device),
                               torch.zeros(count, dtype=torch.long, device=device), [0] * count, widths)
        self.rows, self.prefix = self.batch.req_pool_indices, self.batch.extend_prefix_lens
        self.pages = torch.empty((count, rt.context), dtype=torch.int32, device=device)
        self.meta = FlashAttentionMetadata(
            cache_seqlens_int32=self.batch.seq_lens,
            cu_seqlens_q=torch.nn.functional.pad(self.batch.extend_start_loc, (0, 1), value=sum(widths)),
            page_table=self.pages, max_seq_len_q=max(widths), max_seq_len_k=rt.context,
        )
        if max_width is not None:
            self.widths = torch.tensor(widths, dtype=torch.int32, device=device)
            self.cu = self.meta.cu_seqlens_q
            self.batch.extend_start_loc = self.cu[:-1]
            self.meta.max_seq_len_q = max_width

    def set_widths(self):
        self.batch.extend_seq_lens.copy_(self.widths)
        torch.cumsum(self.widths, dim=0, dtype=torch.int32, out=self.cu[1:])

    def bind(self):
        b, rt = self.batch, self.rt
        _bind_packed[(self.rows.numel(), triton.cdiv(rt.context, 128))](
            rt.table, self.rows, self.prefix, b.extend_seq_lens, b.extend_start_loc, self.pages,
            b.positions, b.out_cache_loc, b.seq_lens, rt.table.stride(0), rt.context, 128,
            triton.next_power_of_2(self.meta.max_seq_len_q))

    @contextmanager
    def active(self):
        """Make this stage's attention metadata the backend's for the calls inside."""
        backend = self.rt.backend
        previous = backend.forward_metadata
        backend.forward_metadata = self.meta
        try:
            with forward_context(ForwardContext(attn_backend=backend), forward_batch=self.batch):
                yield
        finally:
            backend.forward_metadata = previous


@triton.jit(do_not_specialize=["output_stride", "live_count"])
def _verify_packed(ids, predictions, starts, widths, live_rows, previous, lengths,
                   output, accepted, anchors, next_lengths, output_stride, live_count,
                   IDENTITY: tl.constexpr, LANES: tl.constexpr, TILE: tl.constexpr):
    request = tl.program_id(0)
    if IDENTITY:
        packed_row = request
    else:
        lanes = tl.arange(0, LANES)
        ranks = tl.load(live_rows + lanes, lanes < live_count, other=-1)
        packed_row = tl.min(tl.where(ranks == request, lanes, live_count), axis=0)
    live = packed_row < live_count
    start = tl.load(starts + packed_row, live, other=0)
    width = tl.load(widths + packed_row, live, other=0)
    position = tl.arange(0, TILE)
    pred = tl.load(predictions + start + position, position < width, other=-2)
    proposal = tl.load(ids + start + position + 1, position + 1 < width, other=-1)
    # Row width - 1 always supplies the target's bonus token when every proposal matches.
    stop = (position < width) & ((position == width - 1) | (pred != proposal))
    first = tl.min(tl.where(stop, position, TILE), axis=0)
    count = tl.where(live, first + 1, 1)
    old_anchor = tl.load(previous + request)
    new_anchor = tl.load(predictions + start + tl.where(live, first, 0), live, other=0)
    retained = tl.where(live, pred, tl.where(position == 0, old_anchor, 0))
    tl.store(output + request * output_stride + position, retained, position < output_stride)
    tl.store(accepted + request, count)
    tl.store(anchors + request, tl.where(live, new_anchor, old_anchor))
    tl.store(next_lengths + request, tl.load(lengths + request) + count)


def verify_packed(ids, predictions, starts, widths, live_rows, previous_anchors, seq_lens, stride):
    """Accept each request's longest verified prefix of one block.

    `starts` and `widths` describe the packed sequences. `live_rows` maps them to scheduler
    order; None means every request is live, in that order. Returns the padded output IDs, the
    accepted lengths (verified drafts and the target's own next token), the new anchors and the
    new sequence lengths, all in scheduler order.
    """
    size, live = seq_lens.numel(), widths.numel()
    if (size < 1 or live > size or stride < 1 or previous_anchors.numel() != size
            or ids.numel() != predictions.numel() or starts.numel() != live
            or (live_rows is None and live != size) or (live_rows is not None and live_rows.numel() != live)):
        raise ValueError("Inconsistent packed verification shapes")
    output = torch.empty((size, stride), dtype=predictions.dtype, device=predictions.device)
    accepted = torch.empty_like(seq_lens, memory_format=torch.contiguous_format)
    next_lengths = torch.empty_like(accepted)
    anchors = torch.empty(size, dtype=predictions.dtype, device=predictions.device)
    mapping = widths if live_rows is None else live_rows
    _verify_packed[(size,)](
        ids.contiguous(), predictions.contiguous(), starts.contiguous(), widths.contiguous(),
        mapping.contiguous(), previous_anchors.contiguous(), seq_lens.contiguous(),
        output, accepted, anchors, next_lengths, stride, live,
        live_rows is None, triton.next_power_of_2(max(1, live)), triton.next_power_of_2(stride),
    )
    return output, accepted, anchors, next_lengths


class PackedRuntime:
    """The target's stages on packed rows, and the eager paths that need no captured graph."""

    def __init__(self, target, drafter):
        self.target = target
        self.drafter = drafter
        self.device = target.device
        self.table = target.runner.req_to_token_pool.req_to_token
        self.backend = target.runner.attn_backend
        self.context = target.context_limit
        self.sampling = None  # set by RoundCache with LOOPMAX_SAMPLING=1

    def _tensor(self, values, dtype=torch.long):
        return torch.tensor(values, dtype=dtype, pin_memory=True).to(self.device, non_blocking=True)

    def _batch(self, ids, rows, prefixes, widths):
        """An EXTEND batch whose sequence i appends `widths[i]` rows after `prefixes[i]` cached rows."""
        count = len(widths)
        if ids.numel() != sum(widths) or not all(w > 0 for w in widths):
            raise ValueError("A packed EXTEND needs every one of its rows")
        ends = [p + w for p, w in zip(prefixes, widths, strict=True)]
        p, w, s = self._tensor([prefixes, widths, [0, *accumulate(widths[:-1])]], torch.int32).unbind()
        rank = torch.repeat_interleave(torch.arange(count, device=self.device), w, output_size=ids.numel())
        positions = torch.arange(ids.numel(), device=self.device) + (p - s)[rank]
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND, batch_size=count, input_ids=ids,
            req_pool_indices=rows, seq_lens=p + w, seq_lens_cpu=torch.tensor(ends, dtype=torch.int32),
            out_cache_loc=self.table[rows[rank], positions].long(), seq_lens_sum=sum(ends), positions=positions,
            extend_num_tokens=ids.numel(), extend_seq_lens=w, extend_seq_lens_cpu=widths,
            extend_start_loc=s, extend_prefix_lens=p, extend_prefix_lens_cpu=prefixes,
            extend_logprob_start_lens_cpu=widths, is_extend_in_batch=True,
            global_num_token_non_padded_cpu=ids.numel(), capture_hidden_mode=CaptureHiddenMode.NULL,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        batch.loopmax_dense_prefill = False
        return batch

    def forward_stage(self, batch, carried, project):
        """One target stage on the caller's bound attention metadata; optionally its greedy tokens."""
        carried = self.target.model.run_stage(batch, carried)
        return carried, self.project_rows(batch, batch.input_ids, carried) if project else None

    def logits(self, batch, ids, carried):
        """Vocabulary logits of rows a stage returned."""
        model = self.target.model
        head = model.post_executor
        meta = LogitsMetadata.from_forward_batch(batch)
        meta.forward_mode = ForwardMode.TARGET_VERIFY
        if carried.shape[1] != model.config.hidden_size:
            # The head reads the last hidden_size columns of what a stage carries.
            carried = carried[:, -model.config.hidden_size:].contiguous()
        return head.logits_processor(ids, carried, head.lm_head, meta).next_token_logits

    def project_rows(self, batch, ids, carried):
        """The target's greedy token after each row, a few rows at a time to bound the live logits."""
        return torch.cat([self.logits(batch, ids[lo:lo + 256], carried[lo:lo + 256]).argmax(-1)
                          for lo in range(0, carried.shape[0], 256)])

    @torch.inference_mode()
    def prefill(self, batch):
        """First tokens of complete prompts, through the model's ordinary forward."""
        widths = list(batch.extend_lens)
        packed = self._batch(batch.input_ids, batch.req_pool_indices, [0] * len(widths), widths)
        packed.loopmax_dense_prefill = True
        with forward_context(ForwardContext(attn_backend=self.backend), forward_batch=packed):
            self.backend.init_forward_metadata(packed)
            logits = self.target.model.forward(packed.input_ids, packed.positions, packed).next_token_logits
        if sampling.enabled():
            # Sampling: each prompt's last-row logits; the worker draws the first tokens.
            return logits.float()
        return logits.argmax(-1).reshape(-1)

    @torch.inference_mode()
    def decode(self, batch, prefixes, remaining, reserve):
        """One block per request without a captured graph.

        Covers what a round does not: a request within sixteen rows of the context limit (it
        advances one target row at a time) and shapes no round graph was captured for.
        """
        count = len(prefixes)
        anchors = batch.spec_info.bonus_tokens.reshape(count).long()
        # With overlap scheduling an already finished request can still appear. It must not write KV.
        live = [i for i in range(count) if remaining[i] > 0]
        stats = [Counter() for _ in range(count)]
        proposals = [0] * count
        if not live:
            return anchors[:, None], torch.ones_like(batch.seq_lens), anchors, batch.seq_lens, proposals, stats
        widths = [min(BLOCK_WIDTH, remaining[i]) if prefixes[i] + BLOCK_WIDTH <= self.context else 1 for i in live]
        visible = [prefixes[i] for i in live]
        reserve(live, [p + w for p, w in zip(visible, widths, strict=True)])
        everyone = len(live) == count
        rows = batch.req_pool_indices if everyone else batch.req_pool_indices[self._tensor(live)]
        tokens = anchors.new_zeros((len(live), BLOCK_WIDTH))
        tokens[:, 0] = anchors if everyone else anchors[self._tensor(live)]
        drafting = [j for j, width in enumerate(widths) if width > 1]
        if drafting:
            index = self._tensor(drafting)
            lengths = self._tensor([visible[j] for j in drafting], torch.int32)
            # Map entries past a prefix are never read, also for a block cut short by the budget.
            slots = self.table[rows[index], :max(visible[j] for j in drafting)]
            tokens[index, 1:] = self.drafter.propose_blocks(tokens[index, 0], slots, lengths, lengths)
        ids = torch.cat([tokens[j, :width] for j, width in enumerate(widths)])
        packed = self._batch(ids, rows, visible, widths)
        with forward_context(ForwardContext(attn_backend=self.backend), forward_batch=packed):
            self.backend.init_forward_metadata(packed)
            carried, _ = self.forward_stage(packed, None, False)
            _, predictions = self.forward_stage(packed, carried, True)
        output, accepted, next_anchors, next_lengths = verify_packed(
            ids, predictions, packed.extend_start_loc, packed.extend_seq_lens,
            None if everyone else self._tensor(live), anchors, batch.seq_lens, BLOCK_WIDTH)
        for i, width in zip(live, widths, strict=True):
            proposals[i] = width - 1
            stats[i].update(verification_rounds=1, verify_rows=width, blocks=1, eager_rounds=1)
        return output, accepted, next_anchors, next_lengths, proposals, stats

    @torch.inference_mode()
    def decode_sampled(self, batch, prefixes, remaining, reserve, params):
        """`decode` with sampling: one RAW block per request (d-law candidates, rejection-sampled at full depth).

        `params` lists each request's normalised (temperature, top_k, top_p). Returns decode's results and the
        accounting [requests, 5] (accepted proposals, last emitted token is a proposal (never), proposals, blocks,
        terminal proposal (never)).
        """
        count = len(prefixes)
        anchors = batch.spec_info.bonus_tokens.reshape(count).long()
        live = [i for i in range(count) if remaining[i] > 0]
        stats = [Counter() for _ in range(count)]
        proposals = [0] * count
        info = torch.zeros((count, 5), dtype=torch.long, device=self.device)
        if not live:
            return anchors[:, None], torch.ones_like(batch.seq_lens), anchors, batch.seq_lens, proposals, stats, info
        widths = [min(BLOCK_WIDTH, remaining[i]) if prefixes[i] + BLOCK_WIDTH <= self.context else 1 for i in live]
        visible = [prefixes[i] for i in live]
        reserve(live, [p + w for p, w in zip(visible, widths, strict=True)])
        lanes = len(live)
        index_live = self._tensor(live)
        rows = batch.req_pool_indices[index_live]
        values = self._tensor([[params[i][0] for i in live], [params[i][2] for i in live]], torch.float32)
        top_k = self._tensor([params[i][1] for i in live])
        sp = sampling.Params(values[0], top_k, values[1], top_k == 1)
        vocab = self.target.model.config.vocab_size
        uniforms = torch.rand((lanes, 2 * BLOCK_WIDTH + 1), device=self.device)
        laws = torch.zeros((lanes, BLOCK_WIDTH, vocab), dtype=torch.float32, device=self.device)
        tokens = anchors.new_zeros((lanes, BLOCK_WIDTH))
        tokens[:, 0] = anchors[index_live]
        drafting = [j for j, width in enumerate(widths) if width > 1]
        if drafting:
            index = self._tensor(drafting)
            lengths = self._tensor([visible[j] for j in drafting], torch.int32)
            slots = self.table[rows[index], :max(visible[j] for j in drafting)]
            logits = self.drafter.propose_blocks(tokens[index, 0], slots, lengths, lengths, return_logits=True)
            sub = sampling.Params(sp.temperature[index], sp.top_k[index], sp.top_p[index], sp.greedy[index])
            candidates, d = sampling.draft(logits, sub, uniforms[index, :BLOCK_WIDTH - 1], self.sampling.errors)
            tokens[index, 1:] = candidates
            laws[index, :BLOCK_WIDTH - 1] = d
        ids = torch.cat([tokens[j, :width] for j, width in enumerate(widths)])
        packed = self._batch(ids, rows, visible, widths)
        with forward_context(ForwardContext(attn_backend=self.backend), forward_batch=packed):
            self.backend.init_forward_metadata(packed)
            carried, _ = self.forward_stage(packed, None, False)
            final, _ = self.forward_stage(packed, carried, False)
            starts = self._tensor([0, *accumulate(widths[:-1])])
            r = torch.arange(BLOCK_WIDTH - 1, device=self.device)
            length = self._tensor(widths) - 1
            mine = r[None, :] < length[:, None]
            chain = sampling.Chain(torch.where(mine, tokens[:, 1:], 0), length, starts[:, None] + r[None, :],
                                   torch.arange(lanes, device=self.device)[:, None] * BLOCK_WIDTH + r[None, :],
                                   starts + length)
            rank = torch.repeat_interleave(torch.arange(lanes, device=self.device), self._tensor(widths),
                                           output_size=ids.numel())
            errors = self.sampling.errors
            out, emitted, accepted, _ = sampling.verify(
                chain, lambda lo, hi: self.logits(packed, ids[lo:hi], final[lo:hi]), ids.numel(), rank, sp,
                laws.view(-1, vocab), uniforms[:, BLOCK_WIDTH - 1:], errors)
        output = anchors.new_zeros((count, BLOCK_WIDTH))
        output[:, 0] = anchors
        output[index_live] = out
        counts = torch.ones_like(batch.seq_lens)
        counts[index_live] = emitted.to(counts.dtype)
        next_anchors = anchors.clone()
        next_anchors[index_live] = out.gather(1, (emitted - 1)[:, None]).squeeze(1)
        info[index_live, 0] = accepted
        info[index_live, 2] = length
        info[index_live, 3] = 1
        for i, width in zip(live, widths, strict=True):
            proposals[i] = width - 1
            stats[i].update(verification_rounds=1, verify_rows=width, blocks=1, eager_rounds=1)
        return output, counts, next_anchors, batch.seq_lens + counts, proposals, stats, info
