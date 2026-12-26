# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Resolve dynamic PCP eligibility once after binding the real MRV2 caches."""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version

from vllm.logger import logger

from .adapter import DynamicCP
from .calibration import load_profile
from .policy import Capacity
from .telemetry import StreamTimer


def unsupported_reason(vc) -> str | None:
    pc = vc.parallel_config
    if (
        pc.prefill_context_parallel_size,
        pc.data_parallel_size,
        pc.tensor_parallel_size,
        pc.pipeline_parallel_size,
        pc.decode_context_parallel_size,
    ) != (8, 1, 1, 1, 1):
        return "requires PCP8 and DP=TP=PP=DCP=1"
    if pc.nnodes != 1 or pc.use_ubatching:
        return "multi-node or microbatched execution"
    model = vc.model_config
    if not model.enforce_eager or vc.speculative_config is not None or vc.kv_transfer_config is not None:
        return "requires eager execution without speculation or KV transfer"
    if getattr(vc, "lora_config", None) is not None:
        return "LoRA request mappings are unverified"
    if getattr(model, "enable_prompt_embeds", False):
        return "prompt embedding placement is unverified"
    if model.runner_type != "generate" or model.is_multimodal_model or model.is_encoder_decoder or model.is_hybrid:
        return "requires a text-only, non-hybrid decoder"
    if vc.attention_config.hisparse_config is not None or getattr(model.hf_text_config, "sliding_window", None):
        return "sparse offload or sliding-window attention"
    return None


def _projection_method(layer) -> str | None:
    # The Ascend wrapper can dispatch different quantization recipes for
    # different projections even with the same model-level quantization name.
    method = getattr(layer, "quant_method", None)
    if method is None:
        return None
    cls = type(getattr(method, "quant_method", method))
    return f"{cls.__module__}.{cls.__qualname__}"


def _cache_identity(group) -> tuple:
    spec = group.kv_cache_spec
    return (
        group.backend.__name__,
        tuple(sorted(group.layer_names)),
        spec.block_size,
        group.kernel_block_size or spec.block_size,
        getattr(group, "kernel_block_stride", 0),
        str(spec.dtype),
        spec.head_size,
        spec.num_kv_heads,
        getattr(spec, "scale_dim", 0),
        str(getattr(spec, "scale_dtype", None)),
        getattr(spec, "contiguous_cache_components", None),
        getattr(spec, "mla_cache_layout", None),
        getattr(spec, "cache_sparse_sfa_c8", False),
        getattr(spec, "cache_sparse_sfa_turboquant", False),
        getattr(spec, "cache_sparse_li_c8", False),
        getattr(spec, "cache_sparse_li_c4", False),
    )


def _sfa_layer_path(impl, index_backend, top_k: int, active_indexers: set[str]) -> tuple:
    # A layer reusing top-k still runs sparse attention but has no independent
    # Indexer scan. Its main KV must remain independently writable.
    if getattr(impl, "kv_sharing_target_layer_name", None):
        raise ValueError("cross-layer KV sharing is unsupported")
    index = None
    if not impl.skip_topk:
        indexer = getattr(impl.indexer, "impl", None)
        if type(indexer) is not index_backend or indexer.topk_tokens != top_k:
            raise ValueError("indexer backend or effective top-k differs from the model")
        prefix = indexer.k_cache.prefix
        if prefix in active_indexers or not getattr(indexer.k_cache, "cache_enabled", True):
            raise ValueError("shared or disabled Indexer cache")
        active_indexers.add(prefix)
        index = (
            prefix,
            indexer.n_head,
            indexer.head_dim,
            getattr(indexer, "qk_rope_head_dim", None),
            indexer.enable_sparse_li_c8,
            indexer.enable_sparse_li_c4,
            indexer.num_cache_tensors,
            _projection_method(getattr(indexer, "wq_b", None)),
        )
    return (
        impl.num_heads,
        getattr(impl, "q_lora_rank", None),
        impl.kv_lora_rank,
        getattr(impl, "qk_nope_head_dim", None),
        impl.qk_rope_head_dim,
        getattr(impl, "v_head_dim", None),
        impl.uses_packed_sfa_main_cache,
        getattr(impl, "use_glm_int8_qsfa", False),
        str(getattr(impl, "c8_cache_dtype", None)),
        str(impl.preprocess_type),
        getattr(impl._parallel_o_proj, "enabled", False),
        _projection_method(getattr(impl, "q_proj", None)),
        _projection_method(getattr(impl, "o_proj", None)),
        index,
    )


def _sfa_spec(runner, sfa_backend, index_backend, sfa_impl) -> dict:
    vc = runner.vllm_config
    model = vc.model_config
    config = runner.ascend_config
    # Bind only to fully replicated caches. KVPP installs its runtime hooks
    # later in initialize_kv_cache, so inspect its resolved config here.
    if getattr(getattr(config, "kvpp_config", None), "size", 1) != 1:
        raise ValueError("KVPP layer ownership is unsupported")
    if getattr(getattr(config, "sparse_kv_offload_config", None), "enabled", False):
        raise ValueError("sparse KV offload is unsupported")
    if getattr(runner, "shared_kv_cache_layers", None):
        raise ValueError("cross-layer KV sharing is unsupported")
    top_k = getattr(model.hf_text_config, "index_topk", None)
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("missing positive index_topk")
    topk_rows = vc.scheduler_config.max_num_batched_tokens
    layers = vc.compilation_config.static_forward_context
    caches = []
    paths = {}
    index_caches: set[str] = set()
    active_indexers: set[str] = set()
    for groups in runner.attn_groups:
        for group in groups:
            backend = group.backend
            if backend not in (sfa_backend, index_backend):
                raise ValueError("unverified attention backend")
            caches.append(_cache_identity(group))
            if any(getattr(layers.get(name), "kv_sharing_target_layer_name", None) for name in group.layer_names):
                raise ValueError("cross-layer KV sharing is unsupported")
            if backend is index_backend:
                # Missing builder limits would otherwise silently drop the
                # Indexer's independent RoPE, segment and gathered K/scale caps.
                limits = ("_rope_capacity", "_max_num_reqs", "_slot_capacity")
                if not group.metadata_builders or any(
                    getattr(builder, key, 0) <= 0 for builder in group.metadata_builders for key in limits
                ):
                    raise ValueError("missing Indexer metadata capacity")
                index_caches.update(group.layer_names)
                continue
            for name in group.layer_names:
                impl = getattr(layers.get(name), "impl", None)
                if type(impl) is not sfa_impl or not impl.use_pcp or impl.supports_dense_mha_prefill:
                    raise ValueError("unverified SFA execution path")
                # Reused selections are indexed by padded local rows, including
                # rows owned by other requests after a layout change.
                buffer = getattr(impl, "topk_indices_buffer", None)
                if buffer is not None:
                    if buffer.ndim not in (2, 3) or buffer.shape[-1] != top_k or buffer.shape[0] <= 0:
                        raise ValueError("invalid shared top-k buffer shape")
                    topk_rows = min(topk_rows, buffer.shape[0])
                elif impl.skip_topk:
                    raise ValueError("missing shared top-k buffer")
                paths[name] = _sfa_layer_path(impl, index_backend, top_k, active_indexers)
    if not active_indexers or active_indexers != index_caches:
        raise ValueError("missing or mismatched SFA and Indexer cache groups")
    return {
        "top_k": top_k,
        "topk_rows": topk_rows,
        "layers": paths,
        "caches": sorted(caches, key=repr),
        "model": model.architecture,
        "revision": getattr(model, "revision", None),
        "dtype": str(model.dtype),
        "quantization": model.quantization,
        "cache_dtype": getattr(getattr(vc, "cache_config", None), "cache_dtype", None),
        "indexer_kv_dtype": vc.attention_config.indexer_kv_dtype,
        "o_sharding": config.enable_pcp_o_proj_weight_sharding,
        "ep": vc.parallel_config.enable_expert_parallel,
        "eplb": getattr(vc.parallel_config, "enable_eplb", False),
        "moe_backend": str(getattr(getattr(vc, "kernel_config", None), "moe_backend", None)),
        "pcp_shard_decode_requests": getattr(vc.parallel_config, "pcp_shard_decode_requests", None),
        "fused_mc2": config.enable_fused_mc2,
        # AscendConfig normalizes fused MC2 modes 1, 2 and 3 to the same
        # switch. Their effective kernels and shared-expert schedules differ.
        "execution": {
            key: getattr(config, key, None)
            for key in (
                "enable_pcp_embedding_lmhead_weight_sharding",
                "enable_prefill_mc2",
                "_megamoe_supported",
                "megamoe_shared_expert_fusion",
                "mc2_comm_alg",
                "mega_moe_max_tokens",
                "combine_quant_mode",
                "multistream_overlap_shared_expert",
                "weight_nz_mode",
                "fp8_mode",
            )
        },
        "hidden": model.hf_text_config.hidden_size,
        "max_model_len": model.max_model_len,
        "experts": getattr(model.hf_text_config, "n_routed_experts", None),
        "moe_intermediate_size": getattr(model.hf_text_config, "moe_intermediate_size", None),
        "experts_per_token": getattr(model.hf_text_config, "num_experts_per_tok", None),
    }


def _capacity(runner, manager, profile_rows: int) -> Capacity:
    tables = manager._local_block_tables
    slots = manager._gathered_kv_slot_mappings
    global_slots = manager._global_batch_slot_mappings
    if not tables or slots is None or global_slots is None:
        raise ValueError("missing PCP block tables or slot mappings")
    # Restore indices and global slots cover only the scheduled rows. The
    # gathered buffers also include padding in every rank's local stride.
    budget = runner.vllm_config.scheduler_config.max_num_batched_tokens
    global_rows = min(
        budget,
        runner.input_buffers.max_num_tokens,
        global_slots.shape[1],
        manager._hidden_restore_idx_buffer.shape[0],
    )
    segment_caps = [manager.input_buffers.max_num_reqs, *(table.shape[0] for table in tables)]
    row_caps = [profile_rows, manager.input_buffers.max_num_tokens, runner.input_buffers.max_num_tokens]
    gather_caps = [slots.shape[1]]
    config = runner.ascend_config
    if config.enable_fused_mc2 and runner.vllm_config.parallel_config.enable_expert_parallel:
        # Only a worker with initialized EP groups can resolve MegaMoE.
        from vllm_ascend.ascend_forward_context import get_mc2_tokens_capacity, use_cann_megamoe

        if use_cann_megamoe(runner.vllm_config):
            # CANN MegaMoE uses fixed symmetric buffers across the EP group.
            # With TP=DP=PP=1, this group spans exactly the PCP ranks.
            send_rows = get_mc2_tokens_capacity()
            if not send_rows:
                raise ValueError("missing MegaMoE token capacity")
            row_caps.append(send_rows)
            if config.mega_moe_max_tokens:
                # The explicit receive cap is in routed assignments. In the
                # worst case all selected experts can be on a single rank.
                fanout = getattr(runner.model_config.hf_text_config, "num_experts_per_tok", None)
                if type(fanout) is not int or fanout <= 0:
                    raise ValueError("unknown MegaMoE routing fanout")
                gather_caps.append(config.mega_moe_max_tokens // fanout)
    for groups in runner.attn_groups:
        for group in groups:
            if group.kernel_block_table is not None:
                segment_caps.append(group.kernel_block_table.shape[1])
            for builder in group.metadata_builders:
                if hasattr(builder, "_rope_capacity"):
                    row_caps.append(builder._rope_capacity)
                    segment_caps.append(builder._max_num_reqs)
                    gather_caps.append(builder._slot_capacity)
    # Native SFA has no dense prefill workspace. The Indexer reserves
    # separate buffers for local RoPE and gathered PCP slot mappings.
    rows = min(budget, *row_caps)
    gather = min(budget * manager.pcp_world_size, *gather_caps)
    if manager._moe_is_padding is not None:
        gather = min(gather, manager._moe_is_padding.shape[0])
    return Capacity(
        rows, min(segment_caps), gather, min(rows, runner.model_config.max_model_len), max_global_rows=global_rows
    )


def _runtime_key(spec: dict, capacity: Capacity, device: str, software: tuple, budget: tuple) -> str:
    description = ("sfa-pcp8-sync-q-scan-lpt-v2", spec, asdict(capacity), device, software, budget)
    return hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()


def create_dynamic_cp(runner, manager) -> DynamicCP | None:
    """Compare startup fingerprints on the existing PCP CPU group, never the NPU."""
    # Workers only: do not initialize an NPU runtime when loading configuration.
    import torch
    import torch_npu
    import vllm
    from vllm.distributed.parallel_state import get_node_count, get_pcp_group

    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
    from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl
    from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
    from vllm_ascend.utils import get_pcp_profile_num_tokens

    config = runner.ascend_config.dynamic_cp
    vc = runner.vllm_config
    group = get_pcp_group()

    def agree(digest: bytes) -> bool:
        peers: list[bytes | None] = [None] * group.world_size
        torch.distributed.all_gather_object(peers, digest, group=group.cpu_group)
        return all(peer == digest for peer in peers)

    runtime_key = ""
    profile = None
    try:
        reason = unsupported_reason(vc)
        if reason:
            raise ValueError(reason)
        if (
            group.world_size != manager.pcp_world_size
            or group.world_size != vc.parallel_config.prefill_context_parallel_size
            or get_node_count() != 1
            or manager.dcp_world_size != 1
        ):
            raise ValueError("unsupported physical process group")
        if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
            raise ValueError("requires the Ascend 950 hardware profile")
        spec = _sfa_spec(runner, AscendSFABackend, AscendSFAIndexerBackend, AscendSFAImpl)
        budget = (runner.max_num_tokens, runner.max_num_reqs)
        profile_rows = get_pcp_profile_num_tokens(vc, *budget)
        capacity = _capacity(runner, manager, min(profile_rows, spec["topk_rows"]))
        software = (vllm.__version__, version("vllm-ascend"), torch.__version__, torch_npu.__version__)
        device = f"{torch.npu.get_device_name(runner.device.index)}:{torch_npu.npu.get_soc_version()}"
        runtime_key = _runtime_key(spec, capacity, device, software, budget)
    except (AttributeError, LookupError, TypeError, ValueError, PackageNotFoundError, RuntimeError) as error:
        logger.warning("Dynamic PCP cannot verify runtime, using native: %s", error)
    if runtime_key and config.profile_path is not None:
        try:
            profile = load_profile(config.profile_path, runtime_key, config.pcp_layout)
        except (ValueError, OSError) as error:
            logger.warning("Ignoring dynamic PCP profile: %s", error)

    # Every worker participates even after a local table or capability failure.
    fingerprint = (runtime_key, asdict(config), profile.digest if profile else None)
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).digest()
    if not agree(digest) or not runtime_key:
        logger.warning_once("Dynamic PCP disabled: unsupported or inconsistent PCP group")
        return None
    if manager.pcp_rank == 0:
        logger.info(
            "Dynamic PCP mode=%s runtime_key=%s capacity=%s profile=%s",
            config.mode,
            runtime_key,
            capacity,
            profile.digest if profile else "none",
        )
    timer = None
    if config.sample_device_time and manager.pcp_rank == 0:
        timer = StreamTimer(torch.npu.Event, config.ema_alpha, runtime_key)
    return DynamicCP(config, capacity, runtime_key, spec["top_k"], manager.pcp_rank, profile, agree, timer)
