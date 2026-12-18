"""Temperature sampling for the LoopMax runtimes (opt-in: LOOPMAX_SAMPLING=1).

The algorithm is the Transformers backend's (loopmax/inference/sampling.py): a block is drafted from the drafter's law d,
gated and transformed against the shallow law s, and every lane's chain of blocks is verified against the target law p
by rejection sampling. Three things differ, none of which changes the output law:

* every random number is read from a uniform buffer that the caller fills outside CUDA graphs, so no captured graph
  (in particular the conditional WHILE window of the single-request worker) draws random numbers itself;
* a block that passed its gate always proposes its correction (or bonus) `extra`. When no block follows, `extra` is a
  terminal proposal: verified with the deep row that predicts it and, if accepted, emitted as the pending anchor with no
  bonus after it, so its own row state is never used;
* greedy lanes (top_k == 1 after SGLang's normalisation) keep LoopMax's greedy control flow; callers select per lane.

Laws reproduce SGLang's autoregressive sampler: logits / T, SGLang's sampler softmax, and the joint top-k/top-p support of
its FlashInfer backend (both filters applied to the original probabilities, supports intersected, renormalised).

Everything here is plain PyTorch on fixed shapes without host synchronisation, so it runs inside captured graphs.
Errors (a proposal without proposal mass, a draw without mass) set bits of an int32 device flag the host reads with the
result it copies anyway.
"""

import os

import torch

from . import MIN_MATCH

CANDIDATES = 15
BLOCK = CANDIDATES + 1
# Uniforms of one block: candidates, gate, suffix, extra (index 31 unused).
U_CAND = 0
U_GATE = CANDIDATES
U_SUF = U_GATE + MIN_MATCH
U_EXTRA = U_SUF + CANDIDATES - MIN_MATCH
BLOCK_UNIFORMS = 32
assert U_EXTRA < BLOCK_UNIFORMS

# Error bits.
E_RESIDUAL = 1    # a gate correction without residual mass
E_DRAW = 2        # a draw without mass, or a drawn entry without weight
E_PROPOSAL = 4    # a proposal with zero proposal probability
E_CURSOR = 8      # the solo window ran out of uniform rows


def enabled():
    return os.environ.get("LOOPMAX_SAMPLING", "0") == "1"


# ---- laws and draws -------------------------------------------------------------------------------------------------

_OPS = None


def use_reference_ops():
    """Exact PyTorch versions of SGLang's softmax and FlashInfer's filters (CPU tests, small vocabularies)."""
    global _OPS
    _OPS = (lambda x: torch.softmax(x, dim=-1), reference_top_k_renorm, reference_top_p_renorm)


def _ops():
    global _OPS
    if _OPS is None:
        from sglang.kernels.ops.sampling import softmax
        from sglang.srt.layers.sampler import top_k_renorm_prob, top_p_renorm_prob

        _OPS = (softmax, top_k_renorm_prob, top_p_renorm_prob)
    return _OPS


def _strictly_greater(probs):
    """Per entry: count and mass of the entries of its row that are strictly more probable. O(V^2), tests only."""
    greater = probs[..., None, :] > probs[..., :, None]
    return greater.sum(-1), (greater * probs[..., None, :]).sum(-1)


def reference_top_k_renorm(probs, top_k):
    count, _ = _strictly_greater(probs)
    kept = torch.where(count < top_k[:, None], probs, 0)
    return kept / kept.sum(-1, keepdim=True)


def reference_top_p_renorm(probs, top_p):
    _, mass = _strictly_greater(probs)
    kept = torch.where(mass < top_p[:, None], probs, 0)
    return kept / kept.sum(-1, keepdim=True)


def law(logits, temperature, top_k, top_p):
    """Sampler probabilities (fp32) of rows `logits` [m, V] with per-row parameters [m].

    `top_k` >= V and `top_p` == 1 disable a filter (both are still executed). Greedy rows get a valid but unused law.
    """
    softmax, top_k_renorm, top_p_renorm = _ops()
    # Per-row parameters go to FlashInfer as raw pointers: they must be dense (an expanded scalar is not).
    temperature, top_k, top_p = temperature.float().contiguous(), top_k.contiguous(), top_p.float().contiguous()
    # Precondition (as in SGLang's sampler): logits / T finite and the filtered support non-empty, so every law row is
    # finite and non-negative; the in-place masking below is then exactly torch.where(keep, probs, 0).
    probs = softmax(logits.float() / temperature[:, None])
    vocab = probs.shape[-1]
    if LAW_PROBE is not None and not torch.cuda.is_current_stream_capturing():
        _probe_law(probs)
    # A disabled filter keeps every token (SGLang's unfiltered path samples the softmax itself); FlashInfer's fp32
    # top-p search at p = 1 can drop tiny positive entries, so its mask is bypassed on disabled rows.
    # (One filter output alive at a time and in-place masking: these rows are [rows, V] fp32 inside CUDA graphs.)
    keep = top_k_renorm(probs, top_k.clamp(max=vocab).to(torch.int32)) > 0
    keep |= top_k[:, None] >= vocab
    keep_p = top_p_renorm(probs, top_p) > 0
    keep_p |= top_p[:, None] >= 1
    keep &= keep_p
    del keep_p
    probs.mul_(keep)  # probs are finite and >= 0: x * 1 = x, x * 0 = 0, as torch.where(keep, probs, 0)
    return probs.div_(probs.sum(-1, keepdim=True))


# LOOPMAX_DEBUG_LAWPROBE="a,b" (development only; synchronising, never during capture): log every law row whose two most
# probable tokens are a and b (either order), with its six most probable tokens' unfiltered probabilities and the
# calling functions. Run with
# LOOPMAX_DEBUG_EAGER_DECODE=1 so that decode rounds execute eagerly (the same kernels as the graphs).
LAW_PROBE = tuple(int(x) for x in os.environ["LOOPMAX_DEBUG_LAWPROBE"].split(",")) if os.environ.get("LOOPMAX_DEBUG_LAWPROBE") else None


def _probe_law(probs):
    import logging
    import sys
    top = probs.topk(6, dim=-1)
    hit = ((top.indices[:, 0] == LAW_PROBE[0]) & (top.indices[:, 1] == LAW_PROBE[1])) | \
          ((top.indices[:, 0] == LAW_PROBE[1]) & (top.indices[:, 1] == LAW_PROBE[0]))
    rows = hit.nonzero().flatten().tolist()
    if rows:
        callers = "<".join(sys._getframe(k).f_code.co_name for k in range(2, 6))
        for r in rows:
            logging.getLogger(__name__).info(
                "loopmax_law_probe row=%d rows=%d callers=%s top=%s p=%s", r, probs.shape[0], callers,
                top.indices[r].tolist(), [f"{x:.6f}" for x in top.values[r].tolist()])


def flag(errors, bad, bit):
    errors.bitwise_or_(bad.any().to(torch.int32).reshape(1) * bit)


# LOOPMAX_DEBUG_DRAW: device record of the first failing draw (set by the worker; None = off). DRAW_DEBUG["rec"] [12]
# float64: written, site, row, rows, total, finite, index, weight at index, threshold, uniform, positive entries, row
# max; DRAW_DEBUG["row"] [V]: that row's weights.
DRAW_DEBUG = None


def enable_draw_debug(vocab, device):
    """Allocate the LOOPMAX_DEBUG_DRAW record once (before any graph capture) when the variable is set."""
    global DRAW_DEBUG
    if os.environ.get("LOOPMAX_DEBUG_DRAW") and DRAW_DEBUG is None:
        DRAW_DEBUG = dict(rec=torch.zeros(12, dtype=torch.float64, device=device),
                          row=torch.zeros(vocab, dtype=torch.float32, device=device))


def draw(weights, uniforms, errors=None, active=None, site=0):
    """One categorical draw per row of nonnegative `weights` [m, V] (need not be normalised), by inverse CDF.

    `uniforms` [m] lie in [0, 1). The CDF is integer: each row is scaled to a mass of about 2^40 and truncated to int64;
    the int64 cumulative sum is exact and monotone whatever order the GPU adds in (a floating-point cumsum is not:
    CUDA's single-row scan was measured decreasing and rising across zero weights on a real residual row, which let the
    search land on a zero-weight token). Scaling: s1 = 2^clamp(-e, 0, 100) with total = f * 2^e, f in [0.5, 1) (a power
    of two, so w * s1 is exact, also for subnormal rows), then s2 = 2^40 / (total * s1) (finite, <= 2^89), one rounding
    per entry as in the former fp32 CDF. For row totals in [2^-100, 1] (every probability and residual row) total * s1
    has the same mantissa under any power-of-two scaling of the row, so the integer weights are scale invariant; larger
    totals (s1 = 1) use a rounded reciprocal and are not covered by that statement. The
    threshold is floor(k * mass / 2^24) with k = floor(u * 2^24), computed exactly in int64 (u's resolution is 2^-24 in
    fp32), so 0 <= threshold < mass and the first entry whose cumulative sum exceeds it has a positive integer weight,
    hence a positive weight. Entries below about 2^-40 of the row mass are never drawn (at most V * 2^-40 of the mass in
    all). A row with a non-finite or zero total is flagged; its entries are zeroed before the integer conversion.
    With `errors`, bit E_DRAW is set if an `active` row (default: all) has no finite positive mass or the drawn entry
    has no weight.
    """
    w = weights.float()
    total = w.sum(-1, keepdim=True)
    good = (total > 0) & torch.isfinite(total)
    _, e = torch.frexp(torch.where(good, total, 1.0))
    s1 = torch.ldexp(torch.ones_like(total), (-e).clamp_(0, 100))
    s2 = torch.where(good, 2.0 ** 40 / (torch.where(good, total, 1.0) * s1), 0.0)
    scaled = (w * s1).mul_(s2).nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    cdf = scaled.long().cumsum_(-1)  # entries <= ~2^40, sums < 2^56
    mass = cdf[:, -1:]
    k = (uniforms[:, None].float() * 2.0 ** 24).long().clamp_(0, 2 ** 24 - 1)
    threshold = k * (mass >> 24) + ((k * (mass & (2 ** 24 - 1))) >> 24)  # exact floor(k * mass / 2^24) < mass
    index = torch.searchsorted(cdf, threshold, right=True).clamp(max=weights.shape[-1] - 1)
    if errors is not None:
        ok = good.squeeze(-1) & (mass.squeeze(-1) > 0)
        ok = ok & (weights.gather(-1, index) > 0).squeeze(-1)
        if active is not None:
            ok = ok | ~active
        flag(errors, ~ok, E_DRAW)
        if DRAW_DEBUG is not None:
            _record_draw(weights, uniforms, ~ok, total, index, threshold, site)
    return index.squeeze(-1)


def _record_draw(weights, uniforms, bad, total, index, threshold, site):
    """Device-only (graph-safe: no host reads; rows are selected with index_select)."""
    rec, row = DRAW_DEBUG["rec"], DRAW_DEBUG["row"]
    j = bad.int().argmax().view(1)
    w = weights.index_select(0, j)[0].float()
    pick = (lambda t: t.reshape(t.shape[0], -1).index_select(0, j).reshape(-1)[0].double())  # noqa: E731
    at = index.reshape(index.shape[0], -1).index_select(0, j).reshape(1)
    dev = w.device
    vals = torch.stack([torch.ones((), dtype=torch.float64, device=dev),
                        torch.full((), float(site), dtype=torch.float64, device=dev), j[0].double(),
                        torch.full((), float(weights.shape[0]), dtype=torch.float64, device=dev),
                        pick(total), torch.isfinite(w).all().double(), at[0].double(),
                        w.gather(0, at)[0].double(), pick(threshold), pick(uniforms),
                        (w > 0).sum().double(), w.max().double()])
    first = bad.any() & (rec[0] == 0)
    rec.copy_(torch.where(first, vals, rec))
    row[:w.shape[0]].copy_(torch.where(first, w, row[:w.shape[0]]))


def is_stop(tokens, stops):
    """tokens [n, k] against per-lane stop IDs stops [n, s] (-1 pads) -> bool [n, k]."""
    return (tokens[:, :, None] == stops[:, None, :]).any(-1)


class Params:
    """Per-lane sampling parameters [n]. `greedy` lanes follow the greedy control flow."""

    def __init__(self, temperature, top_k, top_p, greedy):
        self.temperature, self.top_k, self.top_p, self.greedy = temperature, top_k, top_p, greedy

    def law(self, logits, owner):
        """Laws of rows `logits` owned by lanes `owner`."""
        return law(logits, self.temperature[owner], self.top_k[owner], self.top_p[owner])


def lane_rows(n, rows_per_lane, device):
    return torch.arange(n, device=device).repeat_interleave(rows_per_lane)


# ---- one block per lane -------------------------------------------------------------------------------------------

def draft(logits, params, uniforms, errors=None, active=None):
    """Candidates and their laws from the drafter's logits [n, c, V]; greedy lanes take the argmax.

    uniforms [n, c]. Returns (candidates [n, c], d [n, c, V]). With `errors`, E_DRAW flags a sampled lane's bad draw;
    `active` [n] (bool) limits the flags to lanes whose result is used (a parked lane's block is discarded).
    """
    n, c, vocab = logits.shape
    flat = logits.reshape(n * c, vocab)
    rows = lane_rows(n, c, logits.device)
    d = params.law(flat, rows)
    report = ~params.greedy if active is None else ~params.greedy & active
    sampled = draw(d, uniforms.reshape(-1), errors, report[rows], site=1).view(n, c)
    greedy = flat.argmax(-1).view(n, c)
    return torch.where(params.greedy[:, None], greedy, sampled), d.view(n, c, vocab)


def gate(candidates, d, s, count, stops, uniforms, params, errors, active=None):
    """The sampled gate of one block per lane (PLAN_v2 Sec. 1.1, PLAN_v3 Sec. D).

    candidates [n, 15]; d [n, 15, V]; s [n, 16, V] shallow laws (row j: law of block row j + 1, row 15 the bonus);
    count [n] valid candidates; stops [n, s]; uniforms [n, 32] in the U_* layout.

    Returns per-lane tensors:
      passed    the gate passed (the suffix was transformed)
      matched   candidates kept before `extra` when it is proposed; otherwise the number of proposals (RAW: count)
      has_extra the block proposes `extra` after `matched` candidates
      extra     that token (0 where has_extra is false)
      stop      the block must not be extended
      shallow   [n, 15] bool: candidate rows whose law is s
    Greedy lanes get values that are never used (callers select the greedy verdict). `active` [n] (bool) limits the
    error flags to lanes whose verdict is used (a parked lane's values are discarded).
    """
    n = candidates.shape[0]
    device = candidates.device
    j = torch.arange(CANDIDATES, device=device)
    lanes = torch.arange(n, device=device)
    sampled = ~params.greedy
    report = sampled if active is None else sampled & active
    valid = j < count[:, None]
    idx = candidates[..., None]
    d_c = d.gather(2, idx).squeeze(-1)
    s_c = s[:, :CANDIDATES].gather(2, idx).squeeze(-1)
    flag(errors, report[:, None] & valid & ~(d_c > 0), E_PROPOSAL)
    ratio = s_c / d_c
    stop_c = is_stop(candidates, stops) & valid
    gate_u = uniforms[:, U_GATE:U_GATE + MIN_MATCH]
    passed = ((count > MIN_MATCH) & ~stop_c[:, :MIN_MATCH].any(1)
              & (gate_u < ratio[:, :MIN_MATCH]).all(1))
    keep = uniforms[:, U_SUF:U_SUF + CANDIDATES - MIN_MATCH] < ratio[:, MIN_MATCH:]
    live = valid[:, MIN_MATCH:]
    rejected = live & ~keep
    stopped = live & keep & stop_c[:, MIN_MATCH:]
    event = rejected | stopped
    has_event = event.any(1)
    first = event.int().argmax(1)
    e = MIN_MATCH + first
    is_rejection = has_event & rejected[lanes, first]
    full = count == CANDIDATES
    has_extra = passed & (is_rejection | (~has_event & full))
    matched = torch.where(is_rejection, e, torch.where(has_event, e + 1, count))
    matched = torch.where(passed, matched, count)
    at = e.clamp(max=CANDIDATES - 1)
    residual = (s[lanes, at] - d[lanes, at]).clamp_min(0)
    weights = torch.where(is_rejection[:, None], residual, s[:, CANDIDATES])
    use = has_extra & sampled
    flag(errors, use & report & is_rejection & ~(residual.sum(-1) > 0), E_RESIDUAL)
    extra = torch.where(use, draw(torch.where(use[:, None], weights, 1.0), uniforms[:, U_EXTRA], errors, use & report,
                                  site=2),
                        0)
    extra_stop = is_stop(extra[:, None], stops)[:, 0]
    stop = ~has_extra | extra_stop
    shallow = passed[:, None] & (j >= MIN_MATCH) & ((j < matched[:, None])
                                                    | (has_extra[:, None] & (j == matched[:, None])))
    return dict(passed=passed, matched=matched, has_extra=has_extra, extra=extra, stop=stop, shallow=shallow)


def block_laws(d, s, shallow, out=None):
    """Law rows of one block [n, 16, V]: row r is the law of block row r + 1 (row 15: the bonus law s_15).

    With `out` ([n, 16, V]) the rows are written in place without [n, 15, V] temporaries: d * (1 - m) + s * m with
    m in {0, 1} is exactly torch.where(m, s, d) for finite laws (a NaN in the unselected law would propagate; law()'s
    precondition excludes it).
    """
    if out is None:
        rows = torch.where(shallow[..., None], s[:, :CANDIDATES], d)
        return torch.cat((rows, s[:, CANDIDATES:]), dim=1)
    m = shallow[..., None].to(out.dtype)
    head = out[:, :CANDIDATES]
    head.copy_(d)
    head.mul_(1 - m)
    head.addcmul_(s[:, :CANDIDATES], m)
    out[:, CANDIDATES:].copy_(s[:, CANDIDATES:])
    return out


def greedy_gate(candidates, predictions, stops):
    """The greedy verdict of rounds._gate: (matched drafts, the shallow token after them, whether it stops)."""
    n = candidates.shape[0]
    i = torch.arange(BLOCK, device=candidates.device)
    cand = torch.cat((candidates, candidates.new_full((n, 1), -1)), 1)
    stopped = is_stop(predictions, stops)
    match = (i < CANDIDATES) & (cand == predictions)
    first = torch.where(stopped | ~match, i, BLOCK).min(1).values
    lanes = torch.arange(n, device=candidates.device)
    at = first.clamp(max=CANDIDATES)
    hit = match[lanes, at] & (first < BLOCK)
    return (first + hit.int()).int(), predictions[lanes, at], (stopped[lanes, at] & (first < BLOCK)).int()


# ---- verification of each lane's proposal chain ---------------------------------------------------------------------

class Chain:
    """Each lane's proposals in verification order.

    tokens [n, L]  proposal IDs (0 past `length`)
    length [n]     proposals per lane
    rows   [n, L]  packed row of the full-depth stage that predicts each proposal (increasing along a lane)
    laws   [n, L]  row of the flattened law buffer holding each proposal's law
    bonus  [n]     packed row predicting the token after the last proposal, or -1 (a terminal `extra`)
    """

    def __init__(self, tokens, length, rows, laws, bonus):
        self.tokens, self.length, self.rows, self.laws, self.bonus = tokens, length, rows, laws, bonus


def verify(chain, row_logits, total_rows, row_lane, params, law_rows, uniforms, errors, chunk=256):
    """Rejection sampling along every lane's chain (PLAN_v2 Sec. 1.3).

    row_logits(lo, hi) -> logits [hi - lo, V] of packed rows lo..hi-1; row_lane [total_rows] the lane owning each row
    (any lane for rows no proposal uses); law_rows [*, V] the flattened law buffer; uniforms [n, >= L + 1] (one
    acceptance uniform per proposal slot, then the final draw at column L). The residual and the bonus use the very
    probability rows the acceptance tests read.

    Returns (emitted tokens [n, L + 1], emitted count [n], accepted proposals [n], predictions [total_rows]): the
    argmax of every row, for the caller's greedy walk.
    """
    tokens, length, rows = chain.tokens, chain.length, chain.rows
    n, width = tokens.shape
    device = tokens.device
    greedy = params.greedy
    vocab = law_rows.shape[-1]
    pos = torch.arange(width, device=device)
    live = pos < length[:, None]
    lanes = torch.arange(n, device=device)
    safe_tokens = tokens.clamp(min=0)
    # q(x) of every proposal, read without gathering whole law rows ([n, width, V] would be large).
    proposal_law = law_rows.reshape(-1)[chain.laws.clamp(min=0) * vocab + safe_tokens]
    flag(errors, live & ~greedy[:, None] & ~(proposal_law > 0), E_PROPOSAL)
    accepted = torch.zeros((n, width), dtype=torch.bool, device=device)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    final_p = torch.zeros((n, vocab), dtype=torch.float32, device=device)
    final_argmax = torch.zeros(n, dtype=torch.long, device=device)
    predictions = []
    for lo in range(0, total_rows, chunk):
        hi = min(total_rows, lo + chunk)
        logits = row_logits(lo, hi)
        probs = params.law(logits, row_lane[lo:hi])
        argmax = logits.argmax(-1)
        predictions.append(argmax)
        local = (rows - lo).clamp(0, hi - lo - 1)
        inside = live & (rows >= lo) & (rows < hi)
        p_x = probs[local, safe_tokens]
        test = torch.where(greedy[:, None], tokens == argmax[local], uniforms[:, :width] * proposal_law < p_x)
        accepted = torch.where(inside, test, accepted)
        rejected = inside & ~test
        has = rejected.any(1) & alive
        first = rejected.int().argmax(1)
        at = local[lanes, first]
        final_p = torch.where(has[:, None], probs[at], final_p)
        final_argmax = torch.where(has, argmax[at], final_argmax)
        # A lane's bonus row, unless a rejection came first (rows increase along a lane).
        here = alive & ~has & (chain.bonus >= lo) & (chain.bonus < hi)
        b = (chain.bonus - lo).clamp(0, hi - lo - 1)
        final_p = torch.where(here[:, None], probs[b], final_p)
        final_argmax = torch.where(here, argmax[b], final_argmax)
        alive = alive & ~has
    ok = accepted | ~live
    count = torch.where(ok.all(1), length, (~ok).int().argmax(1))
    rejected_somewhere = count < length
    terminal = (chain.bonus < 0) & ~rejected_somewhere
    law_at = law_rows[chain.laws[lanes, count.clamp(max=width - 1)].clamp(min=0)]
    weights = torch.where(rejected_somewhere[:, None], (final_p - law_at).clamp_min(0), final_p)
    need = ~greedy & ~terminal
    sampled = draw(torch.where(need[:, None], weights, 1.0), uniforms[:, width], errors, need, site=3)
    final = torch.where(greedy, final_argmax, sampled)
    emitted = torch.where(terminal, length, count + 1)
    out = torch.cat((tokens, tokens.new_zeros((n, 1))), 1)
    slot = torch.arange(width + 1, device=device)[None, :]
    out = torch.where(slot < count[:, None], out, 0)
    out = torch.where((slot == count[:, None]) & ~terminal[:, None], final[:, None], out)
    return out, emitted, count, torch.cat(predictions)


# ---- the chains of the two runtimes ---------------------------------------------------------------------------------

def round_chain(levels, starts, ids, cap):
    """Each lane's proposals over the blocks of one round.

    levels: one dict per executed level with the per-lane sampled verdict `matched`, `has_extra`, `extra` (RAW blocks:
    matched = count, has_extra False). starts [depth, n]: packed row of each lane's block per level, -1 where it has
    none. ids: the deep stage's input IDs. The law of (level l, lane i, block row r + 1) is law row (l * cap + i) * 16 + r.
    """
    depth = len(levels)
    n = starts.shape[1]
    device = starts.device
    width = depth * BLOCK
    j = torch.arange(BLOCK, device=device)
    lanes = torch.arange(n, device=device)
    exists = starts >= 0
    last = exists.int().sum(0) - 1
    tokens = torch.zeros((n, width), dtype=torch.long, device=device)
    rows = torch.zeros((n, width), dtype=torch.long, device=device)
    law_index = torch.zeros((n, width), dtype=torch.long, device=device)
    bonus = torch.full((n,), -1, dtype=torch.long, device=device)
    offset = torch.zeros(n, dtype=torch.long, device=device)
    for level, v in enumerate(levels):
        here = exists[level]
        start = starts[level].clamp(min=0).long()
        matched = v["matched"].long()
        # The extra is proposed when a block follows (it is that block's anchor) or as the chain's terminal proposal.
        with_extra = v["has_extra"] & here
        k = torch.where(here, torch.where(with_extra, matched + 1, matched), 0)
        cand = ids[(start[:, None] + 1 + j[None, :]).clamp(max=ids.numel() - 1)]
        tok = torch.where(with_extra[:, None] & (j[None, :] == matched[:, None]), v["extra"].long()[:, None], cand)
        mine = j[None, :] < k[:, None]
        column = (offset[:, None] + j[None, :]).clamp(max=width - 1)
        tokens.scatter_(1, column, torch.where(mine, tok, tokens.gather(1, column)))
        rows.scatter_(1, column, torch.where(mine, start[:, None] + j[None, :], rows.gather(1, column)))
        index = (level * cap + lanes[:, None]) * BLOCK + j[None, :]
        law_index.scatter_(1, column, torch.where(mine, index, law_index.gather(1, column)))
        bonus = torch.where(here & (last == level) & ~with_extra, start + k, bonus)
        offset = offset + k
    return Chain(tokens, offset, rows, law_index, bonus)


def round_blocks_entered(levels, starts, accepted):
    """Blocks the verifier entered per lane: block l + 1 counts once block l's extra (its anchor) was accepted."""
    n = starts.shape[1]
    exists = starts >= 0
    used = torch.ones(n, dtype=torch.int32, device=starts.device)
    offset = torch.zeros(n, dtype=torch.long, device=starts.device)
    for level in range(len(levels) - 1):
        offset = offset + levels[level]["matched"].long() + 1
        used = used + (exists[level + 1] & (accepted >= offset)).int()
    return used


def solo_chain(ids, width, end, terminal, extra):
    """The single request's proposals: window rows 1..end, the last one replaced by `extra` when terminal.

    ids: staged window IDs [L >= width] (or [n, L] for n windows of the same width); width: rows of the full-depth stage
    (a Python int); end, terminal, extra: [n] device tensors written by each window's last block. Window row r's law is
    law row r; deep row r predicts window row r + 1. A terminal extra after a full last block is window row `width`,
    past the staged rows: `end` can be `width`, so there are `width` proposal slots (the last one only ever holds it).
    """
    device = ids.device
    if ids.dim() == 1:
        ids = ids[None]
    r = torch.arange(width, device=device)
    length = end.long().clamp(max=width)
    staged = ids[:, 1:width].long()
    tokens = torch.cat((staged, staged.new_zeros((staged.shape[0], 1))), 1)
    tokens = torch.where((r[None, :] == length[:, None] - 1) & (terminal[:, None] != 0), extra.long()[:, None], tokens)
    tokens = torch.where(r[None, :] < length[:, None], tokens, 0)
    bonus = torch.where(terminal != 0, torch.full_like(length, -1), length)
    return Chain(tokens, length, r[None, :].expand_as(tokens), 1 + r[None, :].expand_as(tokens), bonus)


def save_kv(pool, slots):
    """Copies of every layer's K/V at `slots` (debug checks that must not change the engine's state)."""
    return [(k[slots].clone(), v[slots].clone()) for k, v in zip(pool.k_buffer, pool.v_buffer)]


def restore_kv(pool, slots, saved):
    for (k, v), (k0, v0) in zip(zip(pool.k_buffer, pool.v_buffer), saved):
        k[slots] = k0
        v[slots] = v0
