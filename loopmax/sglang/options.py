"""What a LOOPMAX server must be configured with, and which requests it serves."""

ALGORITHM = "LOOPMAX"


def prepare_args(server_args):
    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view

    if (resolving_view(server_args).speculative_algorithm or "").upper() != ALGORITHM:
        return
    # SGLang's stock decode capture builds an EAGLE-style verification batch. LoopMax captures
    # its drafter and both target stages itself, after KV allocation.
    declare_resolution(server_args, "loopmax_private_graphs",
                       disable_decode_cuda_graph=True, disable_prefill_cuda_graph=True)


def configure_server(args):
    if not args.speculative_draft_model_path:
        raise ValueError("LOOPMAX requires --speculative-draft-model-path")
    if (args.tp_size, args.pp_size, args.dp_size) != (1, 1, 1):
        raise ValueError("LOOPMAX requires a single GPU (TP=PP=DP=1)")
    if args.max_running_requests is not None and args.max_running_requests < 1:
        raise ValueError("LOOPMAX requires a positive --max-running-requests")
    if args.page_size not in (None, 1) or args.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("LOOPMAX needs unquantized BF16 KV and --page-size 1")
    if args.dtype not in ("auto", "bfloat16", "bf16"):
        raise ValueError("LOOPMAX serves BF16 targets only")
    if any(value not in (None, "fa3") for value in
           (args.attention_backend, args.prefill_attention_backend, args.decode_attention_backend)):
        raise ValueError("LOOPMAX requires --attention-backend fa3")
    if args.disaggregation_mode not in (None, "null") or args.enable_mixed_chunk:
        raise ValueError("LOOPMAX requires local, complete prompt prefill")
    if args.skip_tokenizer_init:
        raise ValueError("LOOPMAX requires a tokenizer to apply the request's stop conditions")
    if args.speculative_num_draft_tokens not in (None, 16):
        raise ValueError("LOOPMAX uses 16 input rows per draft block")
    if args.speculative_num_steps not in (None, 1) or args.speculative_eagle_topk not in (None, 1):
        raise ValueError("LOOPMAX does not use EAGLE steps or branching")
    from .runtime import sampling

    if sampling.enabled():
        # The laws reproduce SGLang's FlashInfer sampler (PLAN_v2 Sec. 2.1, B6).
        if getattr(args, "enable_deterministic_inference", False):
            raise ValueError("LOOPMAX_SAMPLING=1 does not support deterministic inference")
        if getattr(args, "sampling_backend", None) not in (None, "flashinfer"):
            raise ValueError("LOOPMAX_SAMPLING=1 requires --sampling-backend flashinfer")
        args.sampling_backend = "flashinfer"
    args.max_running_requests = args.max_running_requests or 1
    # Reservation, publication and cancellation share the scheduler step.
    args.disable_overlap_schedule = True
    args.page_size = 1
    args.dtype = "bfloat16"
    args.attention_backend = "fa3"
    args.disable_radix_cache = True
    args.chunked_prefill_size = -1
    args.speculative_num_steps = 1
    args.speculative_eagle_topk = 1
    args.speculative_num_draft_tokens = 16


def validate_request(request, manager, *args, **kwargs):
    from sglang.srt.runtime_context import get_spec

    if get_spec().speculative_algorithm != ALGORITHM:
        return
    from .runtime import sampling

    sp = request.sampling_params
    if not sampling.enabled() and sp.top_k != 1:
        raise ValueError("LOOPMAX supports greedy decoding; use temperature=0")
    if sampling.enabled() and (sp.top_k < 1 or not 0 < sp.top_p <= 1 or not sp.temperature > 0):
        raise ValueError("LOOPMAX sampling needs temperature > 0, top_k >= 1 (or -1) and 0 < top_p <= 1")
    unsupported = [name for name in (
        "return_logprob", "return_sampling_mask", "return_hidden_states", "return_routed_experts",
        "return_indexer_topk", "return_entropy", "return_bytes", "require_reasoning",
        "custom_logit_processor", "mm_inputs", "input_embeds", "session_id", "session_params",
        "lora_id", "positional_embed_overrides", "token_type_ids", "token_indices_to_pool",
        "multi_item_delimiter_indices",
    ) if getattr(request, name, None) is not None and getattr(request, name) is not False]
    unsupported += [name for name in (
        "json_schema", "regex", "ebnf", "structural_tag", "custom_params", "watermark",
        "logit_bias", "frequency_penalty", "presence_penalty", "min_new_tokens", "min_p",
    ) if getattr(sp, name, None)]
    if sp.repetition_penalty != 1 or sp.beam_width not in (None, 1):
        unsupported.append("repetition penalty or beam search")
    if sp.n != 1:
        unsupported.append("multiple completions per request")
    if sampling.enabled() and getattr(sp, "sampling_seed", None) is not None:
        unsupported.append("sampling_seed")
    if unsupported:
        raise ValueError("LOOPMAX does not support " + ", ".join(unsupported))
