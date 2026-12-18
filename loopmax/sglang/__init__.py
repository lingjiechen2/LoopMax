"""LoopMax for SGLang 0.5.23: speculative decoding for looped transformers.

SGLang calls `register` in every one of its processes through the `sglang.srt.plugins` entry
point; no SGLang file is modified. It adds

* the Ouro (1.4B, 2.6B) and Huginn-0125 model classes, which also serve plain autoregressive
  decoding, and
* the LOOPMAX speculative algorithm: `--speculative-algorithm LOOPMAX
  --speculative-draft-model-path DRAFTER`.

Environment variables (all optional):

  LOOPMAX_BLOCKS            most draft blocks one verification covers with several running
                            requests (default 2, at most 4). 1 turns hierarchical verification
                            off, also for a single request.
  LOOPMAX_CACHE             where the compiled single-request window is cached (~/.cache/loopmax).
  LOOPMAX_CHECK=1           development: with several running requests, recompute every round
                            and compare tokens and KV.
"""

from functools import lru_cache
import json
from pathlib import Path


def preserve_thinking_delimiters(tokenizer, tokenizer_name, *args, tokenizer_revision=None, **kwargs):
    """Keep Ouro's generated <think> delimiters when SGLang strips special tokens from the output."""
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.errors import HFValidationError
    from tokenizers import Tokenizer

    path = Path(tokenizer_name)
    if path.is_dir():
        config_path = path / "config.json"
    elif not path.exists():
        try:
            cached = try_to_load_from_cache(tokenizer_name, "config.json", revision=tokenizer_revision)
        except HFValidationError:
            # SGLang also resolves storage URIs, which are not Hub repository IDs.
            return
        if not isinstance(cached, str):
            return
        config_path = Path(cached)
    else:
        return
    if not config_path.is_file() or json.loads(config_path.read_text()).get("model_type") != "ouro":
        return
    backend = getattr(tokenizer, "_tokenizer", None)
    if not isinstance(backend, Tokenizer):
        raise ValueError("Ouro requires a Hugging Face fast tokenizer to keep its thinking delimiters")
    state = json.loads(backend.to_str())
    affected = [token for token in state["added_tokens"]
                if token["content"] in ("<think>", "</think>") and token["special"]]
    if affected:
        for token in affected:
            token["special"] = False
        tokenizer._tokenizer = Tokenizer.from_str(json.dumps(state))


def _worker_class(server_args):
    from .worker import LoopMaxWorker

    return LoopMaxWorker


@lru_cache(maxsize=1)
def register():
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo
    from transformers import AutoConfig

    from . import options, worker
    from .models.config import HuginnConfig, LoopMaxDraftConfig, OuroConfig

    class LoopMaxAlgorithm(CustomSpecAlgo):
        # SGLang 0.5.23 calls these on every algorithm; CustomSpecAlgo does not define them. The
        # drafter reads the target's KV cache and hands nothing but token IDs to the scheduler.
        def has_draft_kv(self):
            return False

        def need_topk(self):
            return False

        def carries_draft_hidden_states(self):
            return False

        def create_future_map(self, device, req_to_token_pool, needs_cpu_seq_lens=True,
                              needs_confidence_relay=False):
            from sglang.srt.managers.overlap_utils import FutureMap

            # The worker reads each request's sequence length on the host once per window.
            return FutureMap(device, self, req_to_token_pool, needs_cpu_seq_lens=True,
                             needs_confidence_relay=needs_confidence_relay)

    AutoConfig.register("ouro", OuroConfig, exist_ok=True)
    AutoConfig.register("huginn_raven", HuginnConfig, exist_ok=True)
    AutoConfig.register("loopmax_draft", LoopMaxDraftConfig, exist_ok=True)
    ModelRegistry.register(f"{__name__}.models", strict=True)
    SpeculativeAlgorithm.register(
        options.ALGORITHM, supports_overlap=True, spec_class=LoopMaxAlgorithm,
        validate_server_args=options.configure_server,
    )(_worker_class)
    # These lifecycle points have no dispatch for a registered algorithm in SGLang 0.5.23. Every
    # hook is scoped to LOOPMAX and leaves admission, streaming and KV release to SGLang.
    hooks = [
        ("utils.hf_transformers.tokenizer.get_tokenizer", HookType.AFTER, preserve_thinking_delimiters),
        ("arg_groups.cuda_graph_hook.handle_cuda_graph_config", HookType.BEFORE, options.prepare_args),
        ("managers.tokenizer_manager.TokenizerManager._create_tokenized_object",
         HookType.AFTER, options.validate_request),
        ("speculative.spec_utils.spec_prepare_for_decode", HookType.AROUND, worker.prepare_decode),
        ("managers.schedule_batch.ScheduleBatch._new_tokens_required_next_decode_spec_v2",
         HookType.AROUND, worker.decode_reservation),
        ("managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._resolve_spec_v2_tokens",
         HookType.AROUND, worker.resolve_windows),
        ("managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_decode",
         HookType.AROUND, worker.process_ready_windows),
        ("managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_prefill",
         HookType.AROUND, worker.check_prefill_errors),
        ("managers.scheduler_components.metrics_reporter.SchedulerMetricsReporter.report_decode_stats",
         HookType.AROUND, worker.report_scheduled_decode),
        ("managers.tokenizer_manager.TokenizerManager._calculate_spec_decoding_metrics",
         HookType.AFTER, worker.report_acceptance),
        ("mem_cache.common.release_kv_cache", HookType.BEFORE, worker.finish_request),
        ("managers.scheduler.Scheduler.get_next_batch_to_run", HookType.AROUND, worker.plan_rounds),
    ]
    for target, kind, function in hooks:
        HookRegistry.register("sglang.srt." + target, function, kind)
