"""The single-request window, driven on the device.

One request owns the GPU, so nothing has to be shared between lanes. A block (the drafter and the
shallow stage on its sixteen rows) is captured as one graph. A conditional CUDA graph replays it
for as long as the shallow stage agrees with at least `MIN_MATCH` drafted tokens of the last
block, each time starting the next block after the agreed prefix. The host reads the shape of
the window once and replays a single full-depth graph over all of its rows.
"""

import ctypes as ct
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from unittest.mock import patch
import weakref

import torch
import triton
import triton.language as tl
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

from . import BLOCK_WIDTH, MIN_MATCH, sampling
from .target import _verify_logits_metadata

logger = logging.getLogger(__name__)


@triton.jit
def _gate(candidates, predictions, eos_table, result, COUNT: tl.constexpr, TILE: tl.constexpr):
    i = tl.arange(0, TILE)
    token = tl.load(predictions + i, mask=i <= COUNT, other=0).to(tl.int32)
    proposal = tl.load(candidates + i, mask=i < COUNT, other=-1)
    is_eos = tl.load(eos_table + token)
    match = (i < COUNT) & (proposal == token)
    # The first stop is an EOS, a mismatch, or the all-matched bonus row.
    first = tl.min(tl.where((i <= COUNT) & (~match | is_eos), i, TILE), axis=0)
    matched = first + tl.sum(((i == first) & match).to(tl.int32), axis=0)
    anchor = tl.sum(tl.where(i == first, token, 0), axis=0)
    stop = tl.sum(((i == first) & is_eos).to(tl.int32), axis=0)
    tl.store(result, matched)
    tl.store(result + 1, anchor)
    tl.store(result + 2, stop)


class ShallowGate:
    """The shallow stage's verdict on one block: (matched drafts, its token after them, stop flag)."""

    def __init__(self, device, vocab_size):
        self.eos = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        self.packet = torch.empty(3, dtype=torch.int32, device=device)
        self.stops = frozenset()

    @torch.inference_mode()
    def set_stops(self, ids):
        # Updated between requests only. The graphs captured both pointers once and still see
        # the stop tokens of every later request.
        ids = frozenset(i for i in ids if 0 <= i < self.eos.numel())
        if ids != self.stops:
            self.eos.zero_()
            if ids:
                self.eos.index_fill_(0, torch.tensor(sorted(ids), dtype=torch.long, device=self.eos.device), True)
            self.stops = ids

    def run(self, candidates, predictions):
        count = candidates.numel()
        _gate[(1,)](candidates, predictions, self.eos, self.packet,
                    count, triton.next_power_of_2(count + 1), num_warps=1)
        return self.packet


@triton.jit(do_not_specialize=["visible", "offset"])
def _set_inputs(ids, prefix, boundary, position, anchor, visible, offset):
    tl.store(ids, tl.load(anchor))
    tl.store(prefix, visible)
    tl.store(boundary, visible - offset)
    tl.store(position, offset)


@triton.jit(do_not_specialize=["old_prefix"])
def _after_verify(packet, ids, prefix, boundary, position, old_prefix):
    matched = tl.load(packet)
    visible = old_prefix + matched + 1
    tl.store(ids, tl.load(packet + 1 + matched))
    tl.store(prefix, visible)
    tl.store(boundary, visible)
    tl.store(position, 0)


@triton.jit
def _save(ids, carried, staged_ids, staged_carried, position, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    dest = tl.load(position) + row
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    x = tl.load(carried + row * WIDTH + col, mask=col < WIDTH, other=0)
    tl.store(staged_carried + dest * WIDTH + col, x, mask=col < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(staged_ids + dest, tl.load(ids + row))


class BlockGraphs:
    """One block as one graph: the drafter, the shallow stage on its rows, the gate and the staging copy."""

    @torch.inference_mode()
    def __init__(self, drafter):
        target = drafter.target
        self.drafter = drafter
        self.stages = target.stages
        # Sampling: the same graphs draw, gate and stage the laws of every block (runtime/sampling.py).
        self.sampling = target.stages.sampling
        if self.sampling is not None:
            from .rounds import round_depth

            # LOOPMAX_BLOCKS=1 (one block per window): blocks stay RAW, as in the batched b1 rounds.
            self.gating = round_depth() > 1
            self.rows16 = torch.arange(BLOCK_WIDTH, device=target.device)
            self.count = torch.full((1,), BLOCK_WIDTH - 1 if self.gating else 0, dtype=torch.long,
                                    device=target.device)
        self.offset = torch.zeros(1, dtype=torch.int32, device=target.device)
        self.boundary = drafter.committed_length
        # The first block after a verified window is queued on a stream of its own, so the
        # scheduler can read the window's result while that block runs.
        self.side_stream = torch.cuda.Stream(device=target.device)
        self.packet_ready = torch.cuda.Event()
        self.prefetched = torch.cuda.Event()
        # The graphs own buffers the side stream may still write after a cancelled request.
        weakref.finalize(self, self.side_stream.synchronize)
        processor = target.model.post_executor.logits_processor
        verifier = self.stages.shallow_graphs[BLOCK_WIDTH]
        backend = target.runner.attn_backend
        self.graphs, self.outputs = {}, {}
        for split in (False, True):
            if split and not (drafter.split_graph and target.context_limit >= drafter.split_prefix + BLOCK_WIDTH):
                self.graphs[True], self.outputs[True] = self.graphs[False], self.outputs[False]
                break
            with patch.object(backend, "forward_metadata", verifier.metadata), \
                    patch.object(drafter, "use_split", split), \
                    processor.register_forward_pre_hook(_verify_logits_metadata), \
                    forward_context(ForwardContext(attn_backend=backend), forward_batch=verifier.batch):
                stream = torch.cuda.Stream(device=target.device)
                current = torch.cuda.current_stream(target.device)
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    self._run(verifier)
                    stream.synchronize()
                    # The window's conditional WHILE nodes embed this graph as a child.
                    graph = torch.cuda.CUDAGraph(keep_graph=True)
                    with torch.cuda.graph(graph, stream=stream):
                        self.outputs[split] = self._run(verifier)
                    graph.instantiate()
                    self.graphs[split] = graph
                current.wait_stream(stream)

    def _run_sampled(self, verifier):
        drafter, sm = self.drafter, self.sampling
        logits = drafter._forward(BLOCK_WIDTH - 1)
        row = sm.block_row()
        candidates, d = sampling.draft(logits[None], sm.params, row[:, :BLOCK_WIDTH - 1], sm.errors)
        candidates = candidates[0]
        ids = verifier.batch.input_ids
        ids[:1].copy_(drafter.ids[:1])
        ids[1:].copy_(candidates)
        verifier.prefix.copy_(drafter.prefix_length)
        carried, shallow_logits = verifier._run(drafter.model)
        predictions = shallow_logits.argmax(dim=-1)
        packet = drafter.gate.run(candidates, predictions)  # the greedy verdict
        s = sm.params.law(shallow_logits, sm.lane[:BLOCK_WIDTH])[None]
        v = sampling.gate(candidates[None], d, s, self.count, sm.stops, row, sm.params, sm.errors)
        passed, matched = v["passed"], v["matched"].long()
        # The packet `decide` reads: a failed gate never extends; the next anchor is the block's extra.
        sampled = torch.stack((torch.where(passed, matched, 0), v["extra"],
                               (v["stop"] | ~passed).long()), 1).int()[0]
        packet.copy_(torch.where(sm.greedy, packet, sampled))
        offset = self.offset.long()
        sm.laws.index_copy_(0, sm.law_rows(offset, sm.greedy), sampling.block_laws(d, s, v["shallow"])[0])
        # The window's verification ends with this block unless another one follows and overwrites these.
        extra = v["has_extra"] & ~sm.greedy
        end = torch.where(extra, offset + matched + 1,
                          torch.where(passed & ~sm.greedy, offset + matched, offset + BLOCK_WIDTH - 1))
        sm.end.copy_(end)
        sm.terminal.copy_(extra.int())
        sm.extra.copy_(v["extra"])
        width = carried.shape[1]
        _save[(BLOCK_WIDTH, triton.cdiv(width, 512))](
            ids, carried, self.stages.ids, self.stages.carried, self.offset, width, 512)
        return candidates, predictions

    def _run(self, verifier):
        if self.sampling is not None:
            return self._run_sampled(verifier)
        drafter = self.drafter
        candidates = drafter._forward(BLOCK_WIDTH - 1).argmax(dim=-1)
        ids = verifier.batch.input_ids
        ids[:1].copy_(drafter.ids[:1])
        ids[1:].copy_(candidates)
        verifier.prefix.copy_(drafter.prefix_length)
        carried, predictions = verifier._run(drafter.model)
        drafter.gate.run(candidates, predictions)
        width = carried.shape[1]
        _save[(BLOCK_WIDTH, triton.cdiv(width, 512))](
            ids, carried, self.stages.ids, self.stages.carried, self.offset, width, 512)
        return candidates, predictions

    def _split(self, prefix):
        return prefix >= self.drafter.split_prefix

    def wait_prefetch(self):
        """Order the caller's stream after a block still queued on the side stream."""
        torch.cuda.current_stream(self.offset.device).wait_event(self.prefetched)

    @torch.inference_mode()
    def replay(self, anchor, visible, offset):
        """Run the block that starts `offset` rows into the window, after `visible` cached rows."""
        drafter = self.drafter
        _set_inputs[(1,)](drafter.ids, drafter.prefix_length, self.boundary, self.offset,
                          anchor, visible, offset, num_warps=1)
        self.graphs[self._split(visible)].replay()
        self.stages.valid = offset + BLOCK_WIDTH

    @torch.inference_mode()
    def prefetch(self, packet, prefix, width, remaining):
        """Queue the first block of the next window without a host readback; False if it cannot be.

        `packet[0]` is the number of verified drafts of the window that ended and `packet[1:]`
        its full-depth predictions, so the next anchor and prefix are known on the device. The
        next prefix lies in [prefix + 1, prefix + width].
        """
        last = prefix + width
        if (remaining - width < BLOCK_WIDTH or last + BLOCK_WIDTH > self.drafter.target.context_limit
                or self._split(prefix + 1) != self._split(last)):
            return False
        if self.sampling is not None:
            # The next window's uniforms, ordered before the queued block on the forward stream.
            self.sampling.refill()
        # The result's copy to the host waits for the forward stream, so the block goes to the
        # side stream, after the full-depth graph has read the KV and produced the packet.
        self.packet_ready.record(torch.cuda.current_stream(self.offset.device))
        self.side_stream.wait_event(self.packet_ready)
        with torch.cuda.stream(self.side_stream):
            packet.record_stream(self.side_stream)
            try:
                _after_verify[(1,)](packet, self.drafter.ids, self.drafter.prefix_length,
                                    self.boundary, self.offset, prefix, num_warps=1)
                self.graphs[self._split(last)].replay()
                self.stages.valid = BLOCK_WIDTH
            finally:
                self.prefetched.record(self.side_stream)
        return True


class _Buffers(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("state", "gate", "ids", "visible", "offset")] + [
        (name, ct.c_int) for name in ("limit", "split", "minimum")]


_FIELDS = 6  # Remaining, Base, Blocks, Width, Correction, Tail (solo_window.cu)


def _load_bridge():
    """Compile solo_window.cu once per CUDA version and GPU architecture."""
    source = Path(__file__).with_name("solo_window.cu")
    arch = "".join(map(str, torch.cuda.get_device_capability()))
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    cache = Path(os.environ.get("LOOPMAX_CACHE", Path.home() / ".cache" / "loopmax"))
    cache.mkdir(parents=True, exist_ok=True)
    shared = cache / f"solo-window-cuda{torch.version.cuda}-sm{arch}-{key}.so"
    if not shared.exists():
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        # Publish the complete binary atomically, also when several nodes share the cache.
        with tempfile.TemporaryDirectory(dir=cache) as staging:
            temporary = Path(staging) / shared.name
            subprocess.run([nvcc, "-std=c++17", "-O2", f"-arch=sm_{arch}", "-shared", "-Xcompiler=-fPIC",
                            "--cudart=shared", str(source), "-o", str(temporary)], check=True, timeout=180)
            temporary.replace(shared)
    lib = ct.CDLL(str(shared))
    ptr = ct.c_void_p
    lib.window_create.argtypes = [ptr, ptr, _Buffers, ct.POINTER(ptr), ct.POINTER(ct.c_char_p)]
    lib.window_launch.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int]
    lib.window_destroy.argtypes = [ptr]
    lib.window_destroy.restype = None
    lib.window_error.argtypes = [ct.c_int]
    lib.window_error.restype = ct.c_char_p
    return lib


class DeviceWindow:
    """Blocks chained by a conditional CUDA graph; the host selects the full-depth graph once per window."""

    def __init__(self, drafter):
        self.drafter = drafter
        self.block_graphs = drafter.block_graphs
        self.stages = drafter.target.stages
        self.limit = drafter.target.context_limit
        self.state = torch.empty(_FIELDS, dtype=torch.int32, device=drafter.device)
        self.host = torch.empty_like(self.state, device="cpu", pin_memory=True)
        self.ready = torch.cuda.Event()
        self.lib = _load_bridge()
        self.execution = ct.c_void_p()
        buffers = _Buffers(self.state.data_ptr(), drafter.gate.packet.data_ptr(), drafter.ids.data_ptr(),
                           drafter.prefix_length.data_ptr(), self.block_graphs.offset.data_ptr(), self.limit,
                           drafter.split_prefix, MIN_MATCH)
        stage = ct.c_char_p()
        graphs = self.block_graphs.graphs
        self._check(self.lib.window_create(graphs[False].raw_cuda_graph(), graphs[True].raw_cuda_graph(),
                                           buffers, ct.byref(self.execution), ct.byref(stage)), stage)
        self.cleanup = weakref.finalize(self, self.lib.window_destroy, self.execution)
        logger.info("Captured the single-request LoopMax window (blocks of %d rows, gate %d)", BLOCK_WIDTH, MIN_MATCH)

    def _check(self, status, stage):
        if status:
            where = stage.value.decode() if isinstance(stage, ct.c_char_p) else stage
            raise RuntimeError(f"{where}: {self.lib.window_error(status).decode()} (CUDA {status})")

    @torch.inference_mode()
    def propose(self, anchor, remaining, prefetched=False):
        """Draft and shallow-verify up to `remaining` rows after the committed prefix.

        Returns the window's rows and blocks. `prefetched` says its first block already ran.
        """
        drafter, stages, target = self.drafter, self.stages, self.drafter.target
        prefix = target.cache_length
        if not 1 <= remaining <= self.limit - prefix:
            raise ValueError("The window must fit in the request's reserved KV slots")
        sm = self.block_graphs.sampling
        if prefetched:
            # The window consumes the gate, the staged rows and the KV of the queued block.
            self.block_graphs.wait_prefetch()
        elif sm is not None:
            sm.refill()
        if remaining < BLOCK_WIDTH:
            if prefetched:
                raise RuntimeError("A prefetched block cannot fit this request's tail")
            self._tail(anchor, remaining - 1, prefix, 0)
            return remaining, 1
        if not prefetched:
            self.block_graphs.replay(anchor, prefix, 0)
        if remaining == BLOCK_WIDTH or prefix + 1 + MIN_MATCH + BLOCK_WIDTH > self.limit:
            return BLOCK_WIDTH, 1
        stream = torch.cuda.current_stream(drafter.device)
        self._check(self.lib.window_launch(self.execution, stream.cuda_stream, self.state.data_ptr(),
                                           prefix, remaining), "launch the window graph")
        # The window's only transfer to the host. No shallow verdict is read in between.
        self.host.copy_(self.state, non_blocking=True)
        self.ready.record(stream)
        self.ready.synchronize()
        _, _, blocks, width, correction, tail = self.host.tolist()
        if not (blocks >= 1 and 0 <= tail < BLOCK_WIDTH and 1 <= width <= min(remaining, self.limit - prefix)):
            raise RuntimeError(f"Inconsistent window state: {self.host.tolist()}")
        # The graph staged every whole block. A shorter last block goes through the eager stage.
        stages.valid = width - tail
        if tail:
            offset = width - tail
            self._tail(correction, tail - 1, prefix + offset, offset)
        return width, blocks + int(tail > 0)

    def _tail(self, anchor, count, prefix, offset):
        """A block shorter than sixteen rows, eagerly; with sampling a RAW block that ends the window."""
        drafter, stages, sm = self.drafter, self.stages, self.block_graphs.sampling
        if sm is None:
            candidates = drafter.propose_tail(anchor, count, prefix)
        else:
            row = sm.block_row()
            candidates = drafter.ids[:0]
            if count:
                logits = drafter.propose_tail(anchor, count, prefix, logits=True)
                candidates, d = sampling.draft(logits[None], sm.params, row[:, :count], sm.errors)
                candidates = candidates[0]
                if not sm.is_greedy:  # a greedy window is uncapped and never reads its laws
                    sm.laws[offset + 1:offset + 1 + count].copy_(d[0])
            sm.end.fill_(offset + count)
            sm.terminal.zero_()
        stages.shallow(anchor, candidates, offset, project=False)
