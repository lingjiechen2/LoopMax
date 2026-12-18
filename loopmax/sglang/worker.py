"""The LoopMax worker: SGLang's speculative-decoding request lifecycle around the two runtimes.

With `--max-running-requests 1` the worker binds private graphs to the one running request and
drives its window on the device (runtime.solo). Otherwise every scheduler step is one round over
all running requests (runtime.rounds). Admission, streaming, stop handling and KV release stay
SGLang's; the hooks below adapt the few places that assume a fixed number of tokens per step.
"""

from collections import Counter
from copy import copy
from dataclasses import dataclass
from functools import partial
import json
import logging
import os
from pathlib import Path

import torch
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker

from .options import ALGORITHM
from .runtime import BLOCK_WIDTH, sampling

logger = logging.getLogger(__name__)


@dataclass
class WindowInput:
    """Only the next verified anchor crosses SGLang's relay between two steps."""

    bonus_tokens: torch.Tensor
    future_indices: torch.Tensor | None = None
    topk_p: torch.Tensor | None = None
    topk_index: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None
    dsa_topk_indices: torch.Tensor | None = None
    future_dsa_topk_indices_available: bool = False

    def filter_batch(self, new_indices, new_indices_cpu=None):
        self.bonus_tokens = self.bonus_tokens[new_indices]
        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]

    def merge_batch(self, other):
        if (self.future_indices is None) != (other.future_indices is None):
            if self.bonus_tokens.numel() and other.bonus_tokens.numel():
                raise ValueError("Cannot merge materialized and staged LOOPMAX anchors")
        self.bonus_tokens = torch.cat((self.bonus_tokens, other.bonus_tokens))
        if self.future_indices is None:
            self.future_indices = other.future_indices
        elif other.future_indices is not None:
            self.future_indices = torch.cat((self.future_indices, other.future_indices))


# ---- request state

def _request_stops(req):
    if req.sampling_params.ignore_eos:
        return frozenset()
    stops = set(req.sampling_params.stop_token_ids or ())
    stops.update(req.eos_token_ids or ())
    stops.update(req.tokenizer.additional_stop_token_ids or ())
    if req.tokenizer.eos_token_id is not None:
        stops.add(req.tokenizer.eos_token_id)
    return frozenset(stops)


def _block_probe(req):
    """Whether one stop check on a whole window implies the check on every shorter token prefix."""
    params = req.sampling_params
    if params.stop_regex_strs:
        # A regex can stop matching when further tokens are appended (e.g. '$').
        return False
    if not params.stop_strs:
        return True
    if not all(stop and stop.isascii() for stop in params.stop_strs):
        return False

    from tokenizers import Tokenizer, decoders
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    tokenizer = req.tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    # ByteLevel joins the bytes of all tokens before UTF-8 decoding. Other window boundaries can
    # repair partial multibyte characters, but never erase an ASCII match of a per-token window.
    return (type(backend) is Tokenizer and type(backend.decoder) is decoders.ByteLevel
            and not tokenizer.clean_up_tokenization_spaces
            and getattr(tokenizer.decode, "__func__", None) is PreTrainedTokenizerBase.decode
            and getattr(tokenizer._decode, "__func__", None) is TokenizersBackend._decode)


def _init_request(req):
    req.loopmax_block_probe = _block_probe(req)
    if not hasattr(req, "loopmax_stats"):
        req.loopmax_stats = Counter(accepted_tokens=0, proposed_tokens=0, verification_rounds=0)
        if os.environ.get("LOOPMAX_ROUND_LOG", "0") == "1":   # opt-in: [tokens before, tokens emitted] per round
            req.loopmax_rounds = []


def _params(req):
    """The request's normalised sampling parameters: (temperature, top_k, top_p); top_k == 1 is greedy."""
    sp = req.sampling_params
    return float(sp.temperature), int(sp.top_k), float(sp.top_p)


def _sample_rows(rt, logits, params, errors):
    """First tokens of prompts from their last-row logits [k, V] (sampling), eagerly."""
    values = rt._tensor([[p[0] for p in params], [p[2] for p in params]], torch.float32)
    top_k = rt._tensor([p[1] for p in params])
    probs = sampling.law(logits, values[0], top_k, values[1])
    greedy = top_k == 1
    drawn = sampling.draw(probs, torch.rand(len(params), device=logits.device), errors, ~greedy, site=5)
    return torch.where(greedy, logits.argmax(-1), drawn)


# Columns of the per-lane sampling info a step leaves for the host (one contiguous [n, INFO] D2H copy with the result).
INFO_ACCEPTED, INFO_FINAL_DRAFT, INFO_PROPOSALS, INFO_BLOCKS, INFO_TERMINAL, INFO_ERRORS = range(6)
INFO = 6


def _check_info(info):
    """Raise on a device sampling error of a step (the info rows are on the host)."""
    if info and info[0][INFO_ERRORS]:
        if sampling.DRAW_DEBUG is not None:
            torch.cuda.synchronize()
            rec = sampling.DRAW_DEBUG["rec"].tolist()
            logger.error("loopmax_draw_debug site=%d row=%d rows=%d total=%r finite=%d index=%d weight=%r threshold=%r "
                         "u=%r positive=%d max=%r", *(int(x) if k in (1, 2, 3, 5, 6, 10) else x
                                                       for k, x in enumerate(rec) if k > 0))
            path = os.environ["LOOPMAX_DEBUG_DRAW"]
            torch.save(dict(rec=sampling.DRAW_DEBUG["rec"].cpu(), row=sampling.DRAW_DEBUG["row"].cpu()), path)
            logger.error("loopmax_draw_debug row saved to %s", path)
        raise RuntimeError(f"LOOPMAX sampling failed on the device (error flags {info[0][INFO_ERRORS]:#x})")


def check_prefill_errors(original, processor, batch, result, *args, **kwargs):
    """Prefill results of sampled first tokens carry the step's error flag; check it before the IDs are used."""
    info = getattr(result, "loopmax_info", None)
    if info is not None and batch.spec_algorithm.name == ALGORITHM:
        if result.copy_done is not None:
            result.copy_done.synchronize()
        _check_info(info.tolist())
    return original(processor, batch, result, *args, **kwargs)


def _remaining(req, prefix, context_limit):
    """Rows the request may still verify. Its pending anchor is emitted but not yet in the KV cache."""
    return max(0, min(context_limit - 1,
                      len(req.origin_input_ids) + req.sampling_params.max_new_tokens - 1) - prefix)


def _first_stop(req, tokens):
    """Tokens of a verified window the request emits: up to its first token-by-token stop."""
    if len(tokens) < 2:
        return len(tokens)
    probe = copy(req)
    if req.loopmax_block_probe:
        probe.output_ids = req.output_ids[:]
        probe.output_ids.extend(tokens)
        probe.update_finish_state(len(tokens))
        if not probe.finished():
            return len(tokens)
        probe = copy(req)
    probe.output_ids = req.output_ids[:]
    for count, token in enumerate(tokens, 1):
        probe.output_ids.append(token)
        probe.update_finish_state()
        if probe.finished():
            return count
    return len(tokens)


# ---- hooks into SGLang's scheduler, all scoped to LOOPMAX

def prepare_decode(original, batch):
    if batch.spec_algorithm.name != ALGORITHM:
        return original(batch)
    # Every request owns its KV extent until release. The worker grows the extents on demand and
    # the result processor commits what a window accepted.
    for req in batch.reqs:
        req.decode_batch_idx += 1


def decode_reservation(original, batch, requests, page_size):
    """Let SGLang retract a request before the forward if not even one target row per lane fits."""
    if (batch.spec_algorithm.name != ALGORITHM or not requests
            or not hasattr(requests[0], "loopmax_context_limit")):
        return original(batch, requests, page_size)
    # The spare slots are divided between the lanes at worker entry.
    return sum(req.kv.kv_committed_len >= req.kv.kv_allocated_len
               and _remaining(req, req.kv.kv_committed_len, req.loopmax_context_limit) > 0
               for req in requests)


def _account(result, batch):
    """Cut each request's window at its first stop, on the result SGLang already copied to the host."""
    stride = result.speculative_output_stride
    proposals = result.loopmax_proposed
    if proposals is None:
        # A round leaves the drafts each lane offered on the device; they came over with the result.
        proposals = result.cap_lens.tolist()
    else:
        result.cap_lens = result.accept_lens.new_tensor(proposals)
    tokens = result.next_token_ids.tolist()
    lengths = result.accept_lens.tolist()
    # Sampling: per lane (accepted proposals, last emitted token is a proposal, proposals) and the error flag,
    # copied to pinned memory before SGLang's own copy of the result, which this runs after.
    info = getattr(result, "loopmax_info", None)
    if info is not None:
        info = info.tolist()
        _check_info(info)
        proposals = [row[INFO_PROPOSALS] for row in info]
        result.cap_lens = result.accept_lens.new_tensor(proposals)
    bonus = []
    total = 0
    for i, req in enumerate(batch.reqs):
        if req.finished() or req.is_retracted:
            bonus.append(1)
            continue
        # An accepted terminal extra makes every emitted token a proposal.
        matched = lengths[i] - 1 if info is None else info[i][INFO_ACCEPTED]
        emitted = _first_stop(req, tokens[i * stride:i * stride + lengths[i]])
        total += emitted
        if emitted != lengths[i]:
            result.accept_lens[i] = emitted
        # A stop inside the matched prefix emits drafts only. Otherwise the last emitted token
        # is the target's own.
        bonus.append(int(emitted > matched))
        if getattr(req, "loopmax_rounds", None) is not None:
            # [tokens before, emitted]; with sampling also [proposals, blocks entered, terminal proposal].
            req.loopmax_rounds.append([len(req.output_ids), emitted] + (
                [] if info is None else [info[i][INFO_PROPOSALS], info[i][INFO_BLOCKS], info[i][INFO_TERMINAL]]))
        stats = req.loopmax_stats
        step = result.loopmax_stats[i]
        if info is not None:
            # Blocks this lane entered (not the round's depth), and its terminal proposals.
            step["blocks"] = info[i][INFO_BLOCKS]
            step["terminal_proposals"] = info[i][INFO_TERMINAL]
            step["terminal_extras_emitted"] = int(info[i][INFO_FINAL_DRAFT] and emitted == lengths[i])
        stats.update(step)
        stats["proposed_tokens"] += proposals[i]
        stats["accepted_tokens"] += min(matched, emitted)
    # SGLang takes one bonus count for the whole batch; resolve_windows reconciles the other rows.
    result.num_non_draft_tokens_per_req = max(bonus)
    if info is not None:
        # With lanes of both kinds the scalar bonus count misstates the batch's tokens; report what was emitted.
        result.get_num_generated_tokens = lambda batch_size, total=total: total
    return bonus


def resolve_windows(original, processor, result, batch):
    if batch.spec_algorithm.name != ALGORITHM:
        return original(processor, result, batch)
    bonus = _account(result, batch)
    tokens = original(processor, result, batch)
    for i, (req, count) in enumerate(zip(batch.reqs, bonus, strict=True)):
        if count == result.num_non_draft_tokens_per_req or req.is_retracted or req.finished():
            continue
        previous = result.num_correct_drafts_per_req_cpu[i]
        req.spec_correct_drafts_histogram[previous] -= 1
        req.update_spec_correct_drafts_histogram(previous + 1)
        req.spec_num_correct_drafts += 1
        result.num_correct_drafts_per_req_cpu[i] += 1
        result.num_correct_drafts += 1
    return tokens


def process_ready_windows(original, processor, batch, result):
    """Process and stream only the requests whose window was verified in this step."""
    owners = getattr(result, "loopmax_ready_owners", None)
    if owners is None:
        return original(processor, batch, result)
    # The relay kept next anchors and lengths for the whole batch. The output is in owner order.
    ready = copy(batch)
    ready.loopmax_scheduled_batch = batch
    ready.reqs = [batch.reqs[i] for i in owners]
    if batch.seq_lens_cpu is not None:
        ready.seq_lens_cpu = batch.seq_lens_cpu[owners]
        ready.seq_lens_sum = int(ready.seq_lens_cpu.sum())
    return original(processor, ready, result)


def report_scheduled_decode(original, reporter, can_run_cuda_graph, running_batch=None, num_generated_tokens=0):
    """Report the scheduled concurrency, including requests that joined after the round ran.

    With LOOPMAX_SAMPLING=1 the aggregate accept rate is accepted / proposed drafts: SGLang divides by forward steps x
    (draft tokens - 1), which LoopMax's variable windows do not have. The reporter derives the rate only from
    spec_num_correct_drafts, so that count is scaled for the call and restored unless the call consumed it.
    """
    scheduled = getattr(running_batch, "loopmax_scheduled_batch", running_batch)
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    if not sampling.enabled() or spec.speculative_algorithm != ALGORITHM:
        return original(reporter, can_run_cuda_graph, scheduled, num_generated_tokens)
    per_round = (spec.speculative_num_draft_tokens - 1 if spec.speculative_num_draft_tokens
                 else spec.speculative_num_steps or 0)
    correct, forwards, proposed = (reporter.spec_num_correct_drafts, reporter.spec_num_forward_ct,
                                   reporter.spec_num_cap_tokens)
    reporter.spec_num_correct_drafts = correct * forwards * per_round / proposed if proposed else 0
    try:
        return original(reporter, can_run_cuda_graph, scheduled, num_generated_tokens)
    finally:
        if reporter.spec_num_forward_ct == forwards:  # not reported and reset by this call
            reporter.spec_num_correct_drafts = correct


def report_acceptance(_, manager, meta_info, recv_obj, i):
    from sglang.srt.runtime_context import get_spec

    if get_spec().speculative_algorithm != ALGORITHM or "spec_verify_ct" not in meta_info:
        return
    proposed = recv_obj.spec_num_cap_tokens[i]
    meta_info["spec_num_proposed_drafts"] = proposed
    if proposed:
        meta_info["spec_accept_rate"] = recv_obj.spec_num_correct_drafts[i] / proposed
    else:
        meta_info.pop("spec_accept_rate", None)


# Server totals of the per-request counters, and the round counters of the live worker (both modes; logging only).
REQUEST_TOTALS = Counter()
ROUND_COUNTERS = None
SOLO_COUNTERS = Counter()  # solo mode (no RoundCache): prefill graph use and prefetch attempts
SNAPSHOT_RID_PREFIX = "loopmax-counters"


def finish_request(req, tree_cache, *, checkpoint):
    if req.finished() and req.rid.startswith(SNAPSHOT_RID_PREFIX):
        # An explicit counter snapshot (a client sends this request before tearing the server down).
        logger.info("loopmax_counters_snapshot %s", json.dumps(dict(
            rid=req.rid, rounds=dict(ROUND_COUNTERS or {}), solo=dict(SOLO_COUNTERS), requests=dict(REQUEST_TOTALS),
            # Allocator state of this process (PLAN_v3 J): current/peak allocated and reserved bytes (reserved includes
            # the CUDA-graph pools and the sampling workspaces).
            memory=dict(allocated=torch.cuda.memory_allocated(), peak_allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.memory_reserved(), peak_reserved=torch.cuda.max_memory_reserved()))))
    stats = getattr(req, "loopmax_stats", None)
    if stats is None or not req.finished() or req.rid.startswith(HEALTH_CHECK_RID_PREFIX):
        return
    if not req.rid.startswith(SNAPSHOT_RID_PREFIX):
        REQUEST_TOTALS.update({k: v for k, v in stats.items() if isinstance(v, int)})
        REQUEST_TOTALS["requests"] += 1
    logger.info("loopmax_generation_metrics %s",
                json.dumps(dict(stats, rid=req.rid, output_tokens=len(req.output_ids_through_stop))))
    if getattr(req, "loopmax_rounds", None) is not None:
        logger.info("loopmax_round_log %s", json.dumps(dict(rid=req.rid, rounds=req.loopmax_rounds), separators=(",", ":")))
    del req.loopmax_stats


class _Stash:
    """A decode round computed together with a prefill and not yet handed to the scheduler."""

    round = None


def plan_rounds(original, scheduler, *args, **kwargs):
    """Deliver a stashed round before admitting more prompts; show a prefill the running batch."""
    if _Stash.round is not None:
        scheduler.prefill_decode_interval_min_bs = 0
        scheduler._prefill_decode_interval_remaining = 1
    plan = original(scheduler, *args, **kwargs)
    batch = plan.batch_to_run
    if (batch is not None and batch.forward_mode.is_extend() and batch.spec_algorithm.name == ALGORITHM
            and plan.running_batch is not None and plan.running_batch is not batch
            and not plan.running_batch.is_empty()):
        batch.loopmax_running = plan.running_batch
    return plan


# ---- KV reservations of a round

def _window_budgets(reqs, prefixes, remaining, available):
    """Share the unused KV between the lanes while covering each lane's first block."""
    headroom = [req.kv.kv_allocated_len - p for req, p in zip(reqs, prefixes, strict=True)]
    minimum = [min(n, BLOCK_WIDTH) for n in remaining]
    extra = available - sum(max(0, n - free) for n, free in zip(minimum, headroom))
    if extra < 0:
        # Some requests verify a shorter window until an older request finishes. One target
        # row can always advance a greedy request.
        minimum = [min(n, 1) for n in remaining]
        extra = available - sum(max(0, n - free) for n, free in zip(minimum, headroom))
        if extra < 0:
            raise RuntimeError("The LOOPMAX batch does not satisfy SGLang's decode admission")
    share = extra // len(reqs)
    return [min(n, max(free, first) + share)
            for n, free, first in zip(remaining, headroom, minimum, strict=True)]


def _reserve_windows(batch, limits, indices, ends, *, round_up=True):
    """Grow request-owned KV extents as one allocator transaction."""
    from sglang.srt.mem_cache.allocation import assign_req_to_token_pool_func

    rows, starts, reserved, requests = [], [], [], []
    for i, end in zip(indices, ends, strict=True):
        req = batch.reqs[i]
        start = req.kv.kv_allocated_len
        if end > limits[i]:
            raise ValueError("A LOOPMAX window exceeded the request's KV budget")
        if end <= start:
            continue
        # Amortize slot-map updates across rounds without charging idle lanes for their whole
        # context. `limits` includes the lane's share of the free KV.
        reserved.append(min(limits[i], ((end + 63) // 64) * 64) if round_up else end)
        starts.append(start)
        rows.append(req.kv.req_pool_idx)
        requests.append(req)
    if not rows:
        return
    allocator = batch.token_to_kv_pool_allocator
    slots = allocator.alloc(sum(end - start for start, end in zip(starts, reserved)))
    if slots is None:
        raise RuntimeError("The KV allocator could not honor a scheduled LOOPMAX reservation")
    try:
        offsets = torch.tensor((rows, starts, reserved), dtype=torch.int64, device="cpu",
                               pin_memory=slots.is_cuda).to(slots.device, non_blocking=True)
        assign_req_to_token_pool_func(offsets[0], batch.req_to_token_pool.req_to_token,
                                      offsets[1], offsets[2], slots, len(rows))
    except Exception:
        allocator.free(slots)
        raise
    for req, end in zip(requests, reserved):
        req.kv.kv_allocated_len = end


def _checkpoint_path(path, revision):
    if Path(path).is_dir():
        return str(path)
    from huggingface_hub import snapshot_download

    return snapshot_download(str(path), revision=revision,
                             allow_patterns=["drafter.safetensors", "metadata.json", "config.json"])


class LoopMaxWorker(BaseSpecWorker):
    def __init__(self, *, target_worker, server_args, gpu_id, nccl_port):
        super().__init__()
        self._target_worker = target_worker
        # The drafter reads the target's KV cache. Its projections and graph buffers are not a
        # second model worker or a second KV pool.
        self._draft_worker = None
        self.target = None
        self.single_request = (server_args.max_running_requests or 1) == 1
        self.pending = False  # the next window's first block is already queued on the device

    def init_cuda_graphs(self):
        from sglang.srt.runtime_context import get_spec

        from .runtime.huginn_drafter import HuginnDrafter
        from .runtime.ouro_drafter import OuroDrafter
        from .runtime.packed import PackedRuntime
        from .runtime.rounds import RoundCache, SoloPrefill, round_depth
        from .runtime.target import Target

        spec = get_spec()
        checkpoint = _checkpoint_path(spec.speculative_draft_model_path, spec.speculative_draft_model_revision)
        runner = self.target_worker.model_runner
        drafter = {"ouro": OuroDrafter, "huginn_raven": HuginnDrafter}[runner.model.config.model_type]
        if sampling.enabled() and drafter is not OuroDrafter:
            raise ValueError("LOOPMAX_SAMPLING=1 supports Ouro targets only")
        self.target = Target(runner, single_request=self.single_request)
        try:
            self.drafter = drafter(self.target, checkpoint)
        finally:
            self.target.release_capture_slots()
        self.packed = PackedRuntime(self.target, self.drafter)
        self.check = os.environ.get("LOOPMAX_CHECK") == "1"
        # LOOPMAX_DEBUG_EAGER_DECODE=1 (sampling tests only): every decode step takes the eager path.
        self.debug_eager_decode = os.environ.get("LOOPMAX_DEBUG_EAGER_DECODE") == "1" and sampling.enabled()
        if self.single_request:
            self.single_block = round_depth() == 1
            self.prefill = SoloPrefill(self.packed)
        else:
            self.rounds = RoundCache(self.packed)
            global ROUND_COUNTERS
            ROUND_COUNTERS = self.rounds.counters
            self.rounds.prewarm()

    def clear_cache_pool(self):
        _Stash.round = None
        if self.target is not None:
            if self.single_request:
                self._drop_pending()
            self.target.reset()

    def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None):
        # A batch of counter-snapshot requests only leaves every counter as it was (logging hygiene, Astra v5 B11).
        reqs = getattr(batch, "reqs", None) or []
        snapshot_only = bool(reqs) and all(r.rid.startswith(SNAPSHOT_RID_PREFIX) for r in reqs)
        if snapshot_only:
            saved = [(c, Counter(c)) for c in (ROUND_COUNTERS, SOLO_COUNTERS) if c is not None]
        try:
            if self.single_request:
                return self._forward_single(batch, on_publish)
            return self._forward_rounds(batch, on_publish)
        finally:
            if snapshot_only:
                for c, old in saved:
                    c.clear()
                    c.update(old)

    # ---- one request: the device-driven window
    def _drop_pending(self):
        # A queued block may still write the staging buffers and the request's KV slots.
        self.pending = False
        self.drafter.block_graphs.wait_prefetch()

    def _bind_request(self, batch, req):
        self._drop_pending()
        target = self.target
        prompt = batch.input_ids.numel()
        if (prompt != len(req.origin_input_ids) or req.kv.kv_allocated_len != prompt
                or prompt > target.context_limit):
            raise ValueError("LOOPMAX requires a complete single-request prefill within the context limit")
        pool = self.req_to_token_pool
        row = req.kv.req_pool_idx
        reserve = target.context_limit - prompt
        if reserve:
            suffix = self.token_to_kv_pool_allocator.alloc(reserve)
            if suffix is None:
                raise RuntimeError("Insufficient KV capacity for the LOOPMAX verification window")
            try:
                pool.write((row, slice(prompt, target.context_limit)), suffix.int())
            except Exception:
                self.token_to_kv_pool_allocator.free(suffix)
                raise
            req.kv.kv_allocated_len = target.context_limit
        target.bind_mapping(row, pool.req_to_token[row, :target.context_limit], self.drafter)
        self.drafter.gate.set_stops(_request_stops(req))
        if target.stages.sampling is not None:
            target.stages.sampling.bind(_params(req), _request_stops(req))
        _init_request(req)

    @torch.inference_mode()
    def _forward_single(self, batch, on_publish):
        req, = batch.reqs
        target = self.target
        seq_lens = batch.seq_lens
        accepted = packet = None
        stats = Counter()
        replayed = False
        sm = target.stages.sampling
        info = None
        if batch.forward_mode.is_extend():
            self._bind_request(batch, req)
            anchor = self.prefill.run(batch.input_ids, req.kv.req_pool_idx)
            SOLO_COUNTERS["solo_prefills"] += 1
            SOLO_COUNTERS["solo_prefill_eager"] += int(anchor is None)
            if anchor is None:
                logits = target.forward(batch.input_ids)
                anchor = logits[-1].argmax().reshape(1) if sm is None else sm.sample(logits[-1:])
            else:
                target.cache_length = batch.input_ids.numel()
                if sm is not None:
                    anchor = sm.sample(anchor)
            if sm is not None:
                info = self._publish_single()
            ids = anchor
        else:
            # The pending anchor has been emitted. The target's KV ends just before it.
            prefix = int(batch.seq_lens_cpu[0])
            target.cache_length = prefix
            anchor = batch.spec_info.bonus_tokens.reshape(1).long()
            remaining = _remaining(req, prefix, target.context_limit)
            pending, self.pending = self.pending, False
            if remaining <= 1 or prefix + BLOCK_WIDTH > target.context_limit:
                if pending:
                    self._drop_pending()
                ids = anchor
                accepted = torch.ones_like(seq_lens)
                if remaining:
                    # The last row of the budget or of the context: one autoregressive step.
                    if sm is None:
                        ids = anchor = target.verify_ids(anchor).clone()
                    else:
                        ids = anchor = target.sample_next(anchor, sm)
                        info = self._publish_single()
                    seq_lens = seq_lens + accepted
                    stats["ar_tail_rounds"] = 1
            elif sm is not None:
                # Sampling: a sampled request's window is capped at SoloSampling.CAP rows (PLAN_v2 D2).
                anchor_in = anchor
                cap = BLOCK_WIDTH if self.single_block else (remaining if sm.is_greedy else sm.CAP)
                budget = min(remaining, cap)
                width, blocks = self.drafter.window.propose(anchor, budget, pending)
                packet, window = target.stages.finish_sampled(width)
                replayed = target.stages.replayed
                ids = packet[1:1 + width]
                accepted = packet[:1] + 1
                anchor = ids.gather(0, packet[:1])
                seq_lens = seq_lens + accepted
                if sm.check or sm.debug_rng:
                    self._check_window(req, batch, anchor_in, prefix, width, blocks, packet, stats)
                info = self._publish_single(window, blocks)
                stats.update(verification_rounds=1, verify_rows=width, blocks=blocks,
                             cap_windows=int(width == sm.CAP), eager_full_stages=int(not replayed),
                             prefetched_windows=int(pending))
            else:
                budget = min(remaining, BLOCK_WIDTH) if self.single_block else remaining
                width, blocks = self.drafter.window.propose(anchor, budget, pending)
                candidates, predictions = target.stages.finish(width)
                replayed = target.stages.replayed
                ids = predictions.clone()
                matched = (candidates == ids[:-1]).long().cumprod(0).sum().reshape(1)
                anchor = ids.gather(0, matched)
                accepted = matched + 1
                seq_lens = seq_lens + accepted
                packet = torch.cat((matched, ids))
                stats.update(verification_rounds=1, verify_rows=width, blocks=blocks,
                             eager_full_stages=int(not replayed), prefetched_windows=int(pending))
        if on_publish is not None:
            on_publish(seq_lens)
        if packet is not None:
            self.pending = self.drafter.block_graphs.prefetch(packet, prefix, width, remaining)
            SOLO_COUNTERS["prefetch_attempts"] += 1
            SOLO_COUNTERS["prefetch_queued"] += int(bool(self.pending))
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=ids, next_draft_input=WindowInput(anchor),
            accept_lens=accepted, new_seq_lens=seq_lens, can_run_cuda_graph=replayed,
            speculative_num_draft_tokens=ids.numel(), speculative_output_stride=ids.numel(),
        )
        result.loopmax_stats = [stats]
        result.loopmax_proposed = [ids.numel() - 1]
        if info is not None:
            result.loopmax_info = info
        return result

    def _check_window(self, req, batch, anchor, prefix, width, blocks, packet, stats):
        """Development checks of a sampled window (synchronising): LOOPMAX_DEBUG_RNG=1 and LOOPMAX_CHECK=1."""
        sm, target = self.target.stages.sampling, self.target
        if sm.debug_rng:
            # Every block read its own row, in order, and no row's values were seen in an earlier window.
            used = int(sm.cursor)
            consumed, expected = sm.consumed[:used].cpu(), sm.rng[:used, :4].cpu()
            seen = getattr(self, "_rng_seen", set())
            keys = [tuple(row) for row in consumed.tolist()]
            stats["rng_windows"] += 1
            stats["rng_rows"] += used
            stats["rng_rows_out_of_order"] += int((consumed != expected).any(1).sum())
            stats["rng_rows_reused"] += sum(key in seen for key in keys) + len(keys) - len(set(keys))
            stats["rng_cursor_not_blocks"] += int(used != blocks)
            # A window whose blocks ran on both drafter graphs (short-prefix and split).
            stats["rng_split_crossings"] += int(self.drafter.split_graph
                                                and prefix < self.drafter.split_prefix <= prefix + width - BLOCK_WIDTH)
            seen.update(keys)
            self._rng_seen = seen
            if used > getattr(self, "_rng_max_blocks", 0):
                self._rng_max_blocks = used
                logger.info("loopmax_rng_max_blocks %d (window of %d rows at prefix %d)", used, width, prefix)
        if sm.check and not sm.is_greedy:
            emitted = int(packet[0]) + 1
            tokens = torch.cat((anchor.reshape(1), packet[1:emitted]))
            rows = sm.check_rows[:emitted]
            original = sm.check_logits[rows].float()
            committed = target.cache_length
            target.cache_length = prefix
            processor = target.model.post_executor.logits_processor
            from .runtime.target import _verify_logits_metadata

            pool = target.runner.token_to_kv_pool
            slots = target._slots[prefix:prefix + emitted].long()
            saved = sampling.save_kv(pool, slots)
            with processor.register_forward_pre_hook(_verify_logits_metadata):
                shadow = target.forward(tokens, verifying=True).float()
            # KV drift of the window's committed rows (the rounds check's metric), then the window's own KV back.
            drift = []
            for (k0, v0), k1, v1 in zip(saved, pool.k_buffer, pool.v_buffer):
                for old, new in ((k0, k1[slots]), (v0, v1[slots])):
                    norm = old.float().flatten(1).norm(dim=1).clamp_min(1e-6)
                    drift.append((old.float() - new.float()).flatten(1).norm(dim=1) / norm)
            drift = torch.cat(drift)
            sampling.restore_kv(pool, slots, saved)
            target.cache_length = committed
            dump = os.environ.get("LOOPMAX_DEBUG_DUMP_LOGITS")
            if dump:
                # Real verification rows for the T1f law-parity test (first 4096 rows of the server).
                rows_kept = self.__dict__.setdefault("_dumped", [])
                if sum(r.shape[0] for r in rows_kept) < 4096:
                    rows_kept.append(original.cpu())
                    if sum(r.shape[0] for r in rows_kept) >= 4096 or len(rows_kept) % 20 == 0:
                        torch.save(torch.cat(rows_kept)[:4096], dump)
            p = tuple(t.expand(emitted).contiguous() for t in (sm.temperature, sm.top_k, sm.top_p))
            law_a, law_b = sampling.law(original, *p), sampling.law(shadow, *p)
            expected = packet[1:1 + emitted]
            # Sums go to the request's stats; maxima are kept per server and logged.
            stats["check_rows"] += emitted
            stats["check_support_changes"] += int(((law_a > 0) != (law_b > 0)).sum())
            stats["check_zero_probability_tokens"] += int((law_b.gather(1, expected[:, None]) <= 0).sum())
            stats["check_zero_probability_original"] += int((law_a.gather(1, expected[:, None]) <= 0).sum())
            peaks = self.__dict__.setdefault("_check_peaks", Counter())
            for key, value in (("max_logit_diff", float((original - shadow).abs().max())),
                               ("kv_rel_err_max", float(drift.max())), ("kv_rel_err_median", float(drift.median()))):
                peaks[key] = max(peaks[key], value)
            peaks["windows"] += 1
            if peaks["windows"] % 50 == 1 or stats["check_zero_probability_tokens"]:
                logger.info("loopmax_solo_shadow %s", json.dumps(dict(peaks)))

    def _publish_single(self, window=None, blocks=0):
        """Copy the step's info row (INFO_* columns) with the error flag to a pinned host slot, without waiting.

        `window`: SoloSampling.verify's [emitted, accepted, proposals, terminal accepted]; None for a prefill or an
        autoregressive step (no proposals).
        """
        sm = self.target.stages.sampling
        if not hasattr(self, "_single_host"):
            self._single_host = [torch.zeros((1, INFO), dtype=torch.long, pin_memory=True) for _ in range(3)]
            self._single_turn = 0
        slot = self._single_host[self._single_turn]
        self._single_turn = (self._single_turn + 1) % len(self._single_host)
        if window is None:
            row = torch.cat((sm.errors.new_zeros(INFO - 1, dtype=torch.long), sm.errors.long()))
        else:
            # A terminal proposal: the window's last block proposed its extra (sampled requests only).
            row = torch.cat((window[1:2], window[3:4], window[2:3], window.new_full((1,), blocks),
                             (sm.terminal != 0).long(), sm.errors.long()))
        slot[0].copy_(row, non_blocking=True)
        # Never cleared (see RoundCache.publish): any device error stops the server at the next published step.
        return slot

    # ---- several requests: one round per scheduler step
    def _budget(self, batch, prefixes):
        """Rows each lane may verify this step, and the function that reserves their KV."""
        context = self.target.context_limit
        remaining = [_remaining(req, prefix, context) for req, prefix in zip(batch.reqs, prefixes, strict=True)]
        remaining = _window_budgets(batch.reqs, prefixes, remaining, self.token_to_kv_pool_allocator.available_size())
        # A round binds whole blocks, so a lane with a short budget gets scratch rows of its own.
        limits = [min(context, p + max(n, BLOCK_WIDTH)) for p, n in zip(prefixes, remaining, strict=True)]
        return remaining, partial(_reserve_windows, batch, limits)

    def _prefill(self, batch):
        """First tokens of the prompts in `batch`, inside a round of the running requests if possible."""
        context = self.target.context_limit
        for req, rows, prefix in zip(batch.reqs, batch.extend_lens, batch.prefix_lens, strict=True):
            # A retracted request prefills its prompt and the tokens it had emitted once more.
            if prefix or rows != req.kv.kv_allocated_len or rows > context:
                raise ValueError("LOOPMAX needs a complete local prefill with request-owned KV")
            req.loopmax_stops = _request_stops(req)
            req.loopmax_context_limit = context
            _init_request(req)
        tokens = None if self.debug_eager_decode else self._fuse_prefill(batch)
        if tokens is None:
            tokens = self.rounds.prefill(batch)
        if tokens is None:
            self.rounds.counters["eager_prefills"] += 1
            tokens = self.packed.prefill(batch)
        if self.packed.sampling is not None:
            # The graphs (or the eager prefill) returned each prompt's last-row logits; the step's error flag goes
            # to the host with the first tokens.
            tokens = _sample_rows(self.packed, tokens, [_params(req) for req in batch.reqs], self.packed.sampling.errors)
            info = tokens.new_zeros((len(batch.reqs), INFO - 1), dtype=torch.long)
            return tokens, self.rounds.publish(info)
        if self.check:
            # Development check: the eager prefill rewrites the same prompt KV.
            reference = self.packed.prefill(batch)
            logger.info("loopmax_prefill_check %d/%d first tokens match",
                        int((reference == tokens).sum()), reference.numel())
        return tokens

    def _fuse_prefill(self, batch):
        """Run the waiting prompts inside one decode round of the running requests."""
        running = getattr(batch, "loopmax_running", None)
        if running is None or _Stash.round is not None:
            return None
        self.rounds.counters["fuse_opportunities"] += 1
        del batch.loopmax_running
        reqs = running.reqs
        if not reqs or any(not hasattr(req, "loopmax_stops") or req.finished() for req in reqs):
            return None
        cpu = running.seq_lens_cpu
        prefixes = (cpu if cpu is not None else running.seq_lens).tolist()
        if len(prefixes) != len(reqs) or running.spec_info is None:
            return None
        try:
            remaining, reserve = self._budget(running, prefixes)
        except RuntimeError:
            return None
        out = self.rounds.run(running, prefixes, remaining, [req.loopmax_stops for req in reqs], reserve,
                              prompt=batch, params=[_params(req) for req in reqs])
        if out is None:
            return None
        self.rounds.counters["fused_prefills"] += 1
        result, first_tokens = out
        _Stash.round = list(reqs), result
        return first_tokens

    def _deliver_round(self, batch):
        """Hand the scheduler the round that ran with the previous prefill."""
        stash, _Stash.round = _Stash.round, None
        if stash is None:
            return None
        reqs, (ids, accepted, anchors, seq_lens, proposals, stats, *info) = stash
        info = info[0] if info else None
        count = len(reqs)
        if len(batch.reqs) < count or any(a is not b for a, b in zip(batch.reqs, reqs)):
            # A request left between the two steps. Recomputing overwrites its tentative KV.
            self.rounds.counters["stash_dropped"] += 1
            return None
        if len(batch.reqs) == count:
            return ids, accepted, anchors, seq_lens, proposals, stats, None, info
        # The requests that just prefilled keep their first token as their anchor.
        anchors = torch.cat((anchors, batch.spec_info.bonus_tokens.reshape(-1)[count:].to(anchors.dtype)))
        seq_lens = torch.cat((seq_lens, batch.seq_lens[count:]))
        return ids, accepted, anchors, seq_lens, proposals, stats, list(range(count)), info

    def _decode(self, batch):
        prefixes = batch.seq_lens_cpu.tolist()
        remaining, reserve = self._budget(batch, prefixes)
        if self.packed.sampling is None:
            out = self.rounds.run(batch, prefixes, remaining, [req.loopmax_stops for req in batch.reqs], reserve)
            if out is None:
                self.rounds.counters["eager_decode_rounds"] += 1
                self.rounds.counters["eager_decode_no_round"] += 1
                out = self.packed.decode(batch, prefixes, remaining, reserve)
            return (*out, None, None)
        params = [_params(req) for req in batch.reqs]
        out = None
        if not self.debug_eager_decode:
            out = self.rounds.run(batch, prefixes, remaining, [req.loopmax_stops for req in batch.reqs], reserve,
                                  params=params)
        if out is None:
            self.rounds.counters["eager_decode_rounds"] += 1
            self.rounds.counters["eager_decode_debug" if self.debug_eager_decode else "eager_decode_no_round"] += 1
            *out, info = self.packed.decode_sampled(batch, prefixes, remaining, reserve, params)
            out = (*out, self.rounds.publish(info))
        ids, accepted, anchors, seq_lens, proposals, stats, info = out
        return ids, accepted, anchors, seq_lens, proposals, stats, None, info

    @torch.inference_mode()
    def _forward_rounds(self, batch, on_publish):
        seq_lens = batch.seq_lens
        accepted = proposals = stats = owners = info = None
        if batch.forward_mode.is_extend():
            self.rounds.counters["prefill_steps"] += 1
            ids = anchors = self._prefill(batch)
            if isinstance(ids, tuple):
                ids, info = ids
                anchors = ids
            stride = 1
        else:
            ids, accepted, anchors, seq_lens, proposals, stats, owners, info = (
                (None if self.debug_eager_decode else self._deliver_round(batch)) or self._decode(batch))
            stride = ids.shape[1]
            ids = ids.flatten()
            counters = self.rounds.counters
            counters["decode_steps"] += 1
            if counters["decode_steps"] % 200 == 0:
                logger.info("loopmax_counters %s", json.dumps(dict(counters)))
        if on_publish is not None:
            on_publish(seq_lens)
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=ids, next_draft_input=WindowInput(anchors),
            accept_lens=accepted, new_seq_lens=seq_lens, can_run_cuda_graph=False,
            speculative_num_draft_tokens=stride, speculative_output_stride=stride,
        )
        if stats is not None:
            result.loopmax_stats = stats
            result.loopmax_proposed = None if torch.is_tensor(proposals) else proposals
            if torch.is_tensor(proposals):
                result.cap_lens = proposals
            if owners is not None:
                result.loopmax_ready_owners = owners
        if info is not None:
            result.loopmax_info = info
        return result
