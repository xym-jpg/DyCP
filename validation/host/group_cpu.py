"""Test the two local checkouts with CPU tensors and an eight-process Gloo group.

The device, model and block allocator are stand-ins. Actual host PCP code
applies the plan, lays out slots and restores hidden rows after all-gather.
"""

import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as S


def run(rank, path):
    import manager_host as host
    import torch
    import torch.distributed as dist

    from vllm_ascend.worker.v2.dynamic_cp import model_spec as rt

    group_size = 8
    store = dist.FileStore(path, group_size)
    dist.init_process_group("gloo", rank=rank, store=store, world_size=group_size, timeout=timedelta(seconds=45))
    try:

        def gather(tensor, dim=0):
            result = [torch.empty_like(tensor) for i in range(8)]
            dist.all_gather(result, tensor)
            return torch.cat(result, dim=dim)

        group = S(cpu_group=dist.group.WORLD, world_size=8, all_gather=gather)
        host.module("vllm.distributed.parallel_state", get_node_count=lambda: 1, get_pcp_group=lambda: group)
        host.module("torch_npu", __version__="cpu-test", npu=S(get_soc_version=lambda: 0))
        torch.npu = S(get_device_name=lambda _: "stub")
        sys.modules["vllm"].__version__ = "cpu-test"
        rt.version = lambda _: "test"
        rt.logger.warning_once = rt.logger.warning

        class SFA:
            pass

        class Indexer:
            k_cache = S(prefix="a")
            n_head = 4
            head_dim = 128
            topk_tokens = 64
            num_cache_tensors = 2
            enable_sparse_li_c4 = False
            enable_sparse_li_c8 = True

        class Impl:
            use_pcp = True
            supports_dense_mha_prefill = skip_topk = uses_packed_sfa_main_cache = False
            indexer = S(impl=Indexer())
            num_heads, kv_lora_rank, qk_rope_head_dim = 8, 32, 16
            _parallel_o_proj = None
            preprocess_type = "stub"

        host.module("vllm_ascend.attention.indexer", AscendSFAIndexerBackend=Indexer)
        host.module("vllm_ascend.attention.sfa_v1", AscendSFABackend=SFA, AscendSFAImpl=Impl)
        host.module(
            "vllm_ascend.device.hardware_profile",
            DeviceAdaptorFamily=S(FP8_OPTIMIZED=1),
            get_current_hardware_profile=lambda: S(device_adaptor_family=1),
        )
        host.load("vllm_ascend.utils", host.asc / "utils.py", "get_pcp_profile_num_tokens")
        pc = S(
            prefill_context_parallel_size=8,
            tensor_parallel_size=1,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            nnodes=1,
            use_ubatching=False,
            enable_expert_parallel=True,
        )
        model = S(
            enforce_eager=True,
            runner_type="generate",
            is_multimodal_model=False,
            is_hybrid=False,
            is_encoder_decoder=False,
            architecture="test",
            dtype="test",
            quantization=None,
            max_model_len=4096,
            hf_text_config=S(index_topk=64, hidden_size=256),
        )
        vc = S(
            parallel_config=pc,
            model_config=model,
            speculative_config=None,
            kv_transfer_config=None,
            attention_config=S(hisparse_config=None, indexer_kv_dtype="auto"),
            scheduler_config=S(max_num_batched_tokens=256),
            compilation_config=S(static_forward_context={"a": S(impl=Impl())}),
        )
        cache_spec = S(block_size=128, dtype="test", head_size=48, num_kv_heads=1)
        groups = [
            S(
                backend=b,
                layer_names=["a"],
                kv_cache_spec=cache_spec,
                kernel_block_size=128,
                kernel_block_table=None,
                metadata_builders=[S(_rope_capacity=256, _max_num_reqs=16, _slot_capacity=2048)],
            )
            for b in (SFA, Indexer)
        ]
        runner = S(
            vllm_config=vc,
            model_config=model,
            attn_groups=[groups],
            ascend_config=S(enable_pcp_o_proj_weight_sharding=True, enable_fused_mc2=0),
            input_buffers=S(max_num_tokens=256),
            max_num_tokens=256,
            max_num_reqs=8,
            device=S(index=rank),
        )
        tables = host._cpu_block_tables(capacity=256)
        manager = host._dynamic_manager(rank, "force_rs", tables, True)
        host.up.get_pcp_group = lambda: group
        host.up.async_tensor_h2d = host._mock_async_copy_to_cpu
        for mode in ["force_rs", "force_rotate"]:
            runner.ascend_config.dynamic_cp = host.DynamicCPConfig(mode=mode, verify_plan=True)
            manager._dynamic_cp = rt.create_dynamic_cp(runner, manager)
            assert manager._dynamic_cp is not None
            manager.set_dispatch_batch_req_state(None)
            # Persistent, distinct address spaces for main KV and Indexer K/scale.
            # Compare all cells on every peer after every step, including history.
            replica = torch.full((2048, 2), -1, dtype=torch.int64)
            reference = replica.clone()
            for counts, h, w in (([34], 10, 6), ([18] * 8, 44, 18), ([34], 62, 6)):
                batch = host._dynamic_prefill(counts, h)
                desc = host._dynamic_dispatch(manager, batch)
                assert desc.num_tokens == w
                local = manager.partition_batch(batch, desc)
                rows = torch.repeat_interleave(batch.idx_mapping.long(), torch.tensor(counts))
                addr = rows * 128 + batch.positions
                global_slots = torch.stack([addr, (7 - rows) * 128 + batch.positions + 1024])

                def slot_kernel(idx, start, pos, total, *, out, slots=global_slots):
                    return out[:, :total].copy_(slots)

                tables.compute_slot_mappings = slot_kernel
                main_slots, index_slots = manager.prepare_slot_mappings()
                index_mapping = host.build_pcp_ordered_slot_mapping(
                    global_slots[1], manager.build_attention_context(), torch.empty_like(index_slots)
                )
                torch.testing.assert_close(index_mapping, index_slots)
                for layer, mapping in enumerate((main_slots, index_mapping)):
                    # Independent synthetic payloads stand in for the two cache writes.
                    value = local.input_ids.long() + layer * 4096
                    payload = gather(torch.stack([value, local.positions + layer], dim=1))
                    mask = mapping >= 0
                    assert mapping[mask].unique().numel() == mask.sum() == batch.num_tokens
                    replica[mapping[mask]] = payload[mask]
                    reference[global_slots[layer]] = torch.stack(
                        [batch.input_ids.long() + layer * 4096, batch.positions + layer], dim=1
                    )
                torch.testing.assert_close(replica, reference)
                restored, _, orig = manager.restore_for_sampling(local.input_ids, None)
                torch.testing.assert_close(restored, batch.input_ids)
                assert orig is batch
            changed = host._dynamic_prefill([18] * 8, 10)
            desc = host._dynamic_dispatch(manager, changed)
            if rank == 3:
                changed.num_computed_tokens_np[1] += 1
            try:
                manager.partition_batch(changed, desc)
            except RuntimeError as e:
                assert "committed" in str(e)
            else:
                raise AssertionError("post-dispatch mismatch should stop all ranks")
            bad = host._dynamic_prefill([18] * 8, 10 + (rank == 2))
            try:
                host._dynamic_dispatch(manager, bad)
            except RuntimeError as e:
                assert "differ across ranks" in str(e)
            else:
                raise AssertionError("mismatch should terminate on all ranks")
            assert manager._dynamic_cp.pending is None
        import json

        from vllm_ascend.worker.v2.dynamic_cp.calibration import calibrate
        from vllm_ascend.worker.v2.dynamic_cp.policy import bucket_key
        from vllm_ascend.worker.v2.dynamic_cp.types import StepSnapshot

        key = manager._dynamic_cp.runtime_key
        bucket = bucket_key(StepSnapshot(1, tuple(map(str, range(8))), (18,) * 8, (10,) * 8, 8), "native")
        data, report = calibrate(
            json.dumps(
                dict(
                    runtime_key=key,
                    pcp_layout="native",
                    bucket=bucket,
                    native_us=1000,
                    rs_us=910,
                    split="train" if i < 5 else "validation",
                    p90_guard_passed=True,
                )
            )
            for i in range(15)
        )
        assert report["covered_buckets"] == 1
        profile = Path(path + ".json")
        if rank == 0:
            profile.write_text(json.dumps(data))
        dist.barrier()
        runner.ascend_config.dynamic_cp = host.DynamicCPConfig(mode="auto", verify_plan=True, profile_path=str(profile))
        manager._dynamic_cp = rt.create_dynamic_cp(runner, manager)
        for history, expected in [(10, "rs"), (28, "native")]:
            batch = host._dynamic_prefill([18] * 8, history)
            desc = host._dynamic_dispatch(manager, batch)
            local = manager.partition_batch(batch, desc)
            assert manager._dynamic_cp.previous == expected
            restored, _, orig = manager.restore_for_sampling(local.input_ids, None)
            torch.testing.assert_close(restored, batch.input_ids)
        runner.ascend_config.dynamic_cp = host.DynamicCPConfig(mode="auto", verify_plan=(rank == 5))
        assert rt.create_dynamic_cp(runner, manager) is None
        dist.barrier()
        if rank == 0:
            print(
                "PASS: eight CPU/Gloo ranks, forced RS and rotation with synthetic cache replicas, "
                "auto hit/miss with synthetic calibration, 8 restores, empty plans, divergent "
                "histories before and after dispatch, and an inconsistent group configuration."
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    import multiprocessing

    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    path = str(Path(tmp.name) / "gloo")
    c = multiprocessing.get_context("spawn")
    jobs = [c.Process(target=run, args=(rank, path)) for rank in range(8)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join(90)
    for j in jobs:
        if j.is_alive():
            j.terminate()
    if any(j.exitcode != 0 for j in jobs):
        raise SystemExit(1)
