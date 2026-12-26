# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Host tests for prefill gating, paired timings, and dispatch lifetime."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from vllm_ascend.worker.v2.dynamic_cp.adapter import DynamicCP
from vllm_ascend.worker.v2.dynamic_cp.calibration import Estimate, Profile
from vllm_ascend.worker.v2.dynamic_cp.config import DynamicCPConfig
from vllm_ascend.worker.v2.dynamic_cp.layout import build_plan
from vllm_ascend.worker.v2.dynamic_cp.model_spec import _capacity, _runtime_key, _sfa_spec, unsupported_reason
from vllm_ascend.worker.v2.dynamic_cp.policy import Capacity, bucket_key, decide
from vllm_ascend.worker.v2.dynamic_cp.telemetry import StreamTimer
from vllm_ascend.worker.v2.dynamic_cp.types import StepSnapshot


def _step(n=32, q=18, h=1024):
    return StepSnapshot(1, tuple(map(str, range(n))), (q,) * n, (h,) * n, 8)


def _state():
    step = _step()
    return SimpleNamespace(
        has_prefill=True,
        req_ids=list(step.request_order),
        idx_mapping_np=np.arange(len(step.q)),
        num_tokens=sum(step.q),
        prefill_len_np=np.add(step.q, step.h),
        num_scheduled_tokens=np.array(step.q),
        num_computed_prefill_tokens_np=np.array(step.h),
        prefill_runs_as_decode_np=None,
        num_draft_tokens_np=None,
        is_prefilling_np=np.ones(len(step.q), dtype=bool),
    )


class TestDynamicCP(TestCase):
    def setUp(self):
        self.capacity = Capacity(1116, 64, 8192 * 8, 1116)
        self.config = DynamicCPConfig(mode="force_rs")

    def test_configuration_rejects_unsafe_input(self):
        self.assertEqual(DynamicCPConfig().mode, "off")
        for invalid in (
            {"mode": "RS"},
            {"rs_sync": "deferred"},
            {"policy": "load_threshold"},
            {"sample_every_steps": 0},
            {"max_rank_rows": True},
            {"max_rank_rows": -1},
            {"min_saving_ratio": float("nan")},
            {"min_saving_ratio": 1},
            {"exploration_rate": 0.01},
            {"profile_path": ""},
            {"verify_plan": "false"},
            {"sample_device_time": 1},
            {"unknown_option": "shadow"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                DynamicCPConfig(**invalid)

    def test_capacity_is_mandatory_even_for_forced_layouts(self):
        for step, changes, reason in (
            (_step(n=7), {}, "empty_rank"),
            (_step(n=1, q=8192), {}, "empty_rank"),
            (_step(), {"max_rows": 71}, "rank_rows"),
            (_step(), {"max_segments": 3}, "block_table_rows"),
            (_step(), {"max_gather_rows": 575}, "gather_rows"),
            (_step(), {"max_global_rows": 575}, "global_rows"),
            (_step(), {"max_segment_len": 17}, "segment_length"),
            (_step(n=9, q=128), {}, "rank_rows"),
        ):
            with self.subTest(reason=reason, changes=changes):
                result = decide(step, self.config, replace(self.capacity, **changes), 2048, None, "native")
                self.assertEqual((result.plan.layout, result.reason), ("native", reason))
        for limit in (71, 8192):
            config = replace(self.config, max_rank_rows=limit)
            result = decide(_step(), config, replace(self.capacity, max_rows=71), 2048, None, "native")
            self.assertEqual(result.plan.layout, "native")
        rotate = replace(self.config, mode="force_rotate")
        self.assertEqual(decide(_step(q=192), rotate, self.capacity, 2048, None, "native").plan.layout, "native")

    def test_net_saving_requires_coverage_and_strict_margin(self):
        step = _step()
        config = replace(self.config, mode="auto")
        key = bucket_key(step, "native")
        table = Profile("test", {key: Estimate(1000, 41, 10, 12)})
        tie = Profile("test", {key: Estimate(1000, 40, 10, 12)})
        for snapshot, previous, profile, expected in (
            (step, "native", table, "rs"),
            (step, "native", tie, "native"),
            (step, "native", None, "native"),
            (step, "rs", table, "native"),
            (_step(h=1025), "native", table, "native"),
        ):
            with self.subTest(previous=previous, expected=expected):
                result = decide(snapshot, config, self.capacity, 2048, profile, previous)
                self.assertEqual(result.plan.layout, expected)
        config = replace(config, pcp_layout="rotate")
        self.assertEqual(decide(step, config, self.capacity, 2048, tie, "native").plan.layout, "rotate")
        self.assertEqual(decide(step, config, self.capacity, 2048, None, "native").plan.layout, "native")

    def test_auto_uses_previous_layout_and_skips_uncovered_work(self):
        table = Profile("test", {bucket_key(_step(), "native"): Estimate(1000, 60, 10, 12)})
        adapter = DynamicCP(replace(self.config, mode="auto"), self.capacity, "test", 2048, 0, table)
        adapter.prepare(_state(), 8)
        self.assertEqual(adapter.pending.plan.layout, "rs")
        adapter.finish_partition(True)
        # Only the native -> RS transition is measured. RS -> RS must fall
        # back without computing candidate layouts on this unsampled step.
        with patch("vllm_ascend.worker.v2.dynamic_cp.policy.build_plan", side_effect=AssertionError):
            adapter.prepare(_state(), 8)
        self.assertIsNone(adapter.pending)
        adapter.finish_partition(True)
        self.assertEqual(adapter.previous, "native")

    def test_unsampled_decisions_keep_the_same_capacity_checks(self):
        for mode in ("auto", "force_rs"):
            for step in (_step(), _step(n=8, q=1024, h=0), _step(n=7), _step(n=9, q=128)):
                config = replace(self.config, mode=mode)
                profile = Profile("test", {bucket_key(step, "native"): Estimate(1000, 80, 10, 16)})
                args = (step, config, self.capacity, 2048, profile, "native")
                observed = decide(*args)
                with patch("vllm_ascend.worker.v2.dynamic_cp.policy.build_plan", wraps=build_plan) as build:
                    fast = decide(*args, observe=False)
                    self.assertEqual([c.args[1] for c in build.call_args_list], ["rs"])
                if observed.plan.layout == "native":
                    self.assertIsNone(fast)
                else:
                    self.assertEqual(fast.plan, observed.plan)

    def test_shadow_observes_but_never_commits_or_logs_request_ids(self):
        adapter = DynamicCP(replace(self.config, mode="shadow", sample_every_steps=2), self.capacity, "test", 2048, 0)
        state = _state()
        state.req_ids[0] = "private-request"
        with patch("vllm_ascend.worker.v2.dynamic_cp.telemetry.logger.info") as info:
            adapter.prepare(state, 8)
            self.assertIsNone(adapter.pending)
            adapter.prepare(state, 8)
            self.assertIsNone(adapter.pending)
            self.assertEqual(info.call_count, 1)
            record = info.call_args.args[1]
            self.assertNotIn("private-request", record)
            self.assertIn('"choice":"native"', record)
            self.assertIn('"padding":448', record)
            self.assertIn('"layout":"rs"', record)

    def test_shadow_reports_the_actual_rotated_comparison(self):
        config = replace(self.config, mode="shadow", pcp_layout="rotate", sample_every_steps=1)
        profile = Profile("test", {bucket_key(_step(), "native"): Estimate(1000, 40, 10, 12)})
        adapter = DynamicCP(config, self.capacity, "test", 2048, 0, profile)
        with patch("vllm_ascend.worker.v2.dynamic_cp.telemetry.logger.info") as info:
            adapter.prepare(_state(), 8)
        record = json.loads(info.call_args.args[1])
        self.assertEqual((record["choice"], record["would_choose"]), ("native", "rotate"))
        self.assertEqual(record["rotated_baseline"]["segments"], [36] * 8)
        self.assertEqual(record["alternative"]["segments"], [4] * 8)
        self.assertIsNone(adapter.pending)

    def test_verify_includes_empty_and_rejected_steps(self):
        calls = []

        def agree(signature):
            calls.append(signature)
            return True

        config = replace(self.config, verify_plan=True)
        adapter = DynamicCP(config, self.capacity, "test", 2048, 0, agree=agree)
        adapter.prepare(None, 8)
        for field, value in (
            ("num_scheduled_tokens", 0),
            ("num_scheduled_tokens", 1),
            ("num_computed_prefill_tokens_np", -1),
            ("is_prefilling_np", False),
            ("prefill_runs_as_decode_np", True),
            ("num_draft_tokens_np", 1),
            ("prefill_len_np", 1030),
        ):
            state = _state()
            if getattr(state, field) is None:
                setattr(state, field, np.zeros(32, dtype=int))
            getattr(state, field)[0] = value
            adapter.prepare(state, 8)
            self.assertIsNone(adapter.pending)
        self.assertEqual(len(calls), 8)
        disagree = DynamicCP(config, self.capacity, "test", 2048, 0, agree=lambda _: False)
        with self.assertRaisesRegex(RuntimeError, "differ across ranks"):
            disagree.prepare(_state(), 8)
        self.assertIsNone(disagree.pending)

    def test_device_samples_do_not_wait_or_publish_abandoned_work(self):
        config = replace(self.config, mode="auto", sample_every_steps=1, sample_device_time=True)
        profile = Profile("test", {bucket_key(_step(), "native"): Estimate(1000, 60, 10, 12)})
        events = [Mock(spec=["record", "query", "elapsed_time"]) for _ in range(5)]
        events[0].elapsed_time.return_value = 1.5
        events[1].query.side_effect = [False, True]
        events[3].elapsed_time.return_value = 2.0
        events[4].query.return_value = True
        timer = StreamTimer(Mock(side_effect=events), 0.5, "test")
        adapter = DynamicCP(config, self.capacity, "test", 2048, 0, profile, timer=timer)
        with patch("vllm_ascend.worker.v2.dynamic_cp.telemetry.logger.info") as info:
            adapter.prepare(_state(), 8)
            adapter.finish_partition(True)
            adapter.finish_step(True)
            events[0].elapsed_time.assert_not_called()
            # Drop this step before partition. It must not consume an end event.
            adapter.prepare(_state(), 8)
            adapter.finish_step(False)
            self.assertIsNone(adapter.pending)
            adapter.finish_partition(True)  # An intervening native step
            adapter.prepare(_state(), 8)
            adapter.finish_partition(True)
            adapter.finish_step(True)
        samples = [json.loads(c.args[1]) for c in info.call_args_list if c.args[0] == "dynamic_cp_timing %s"]
        self.assertEqual([s["step_id"] for s in samples], [1, 3])
        self.assertEqual([s["forward_stream_ema_us"] for s in samples], [1500, 1750])

    def test_frozen_dispatch_rejects_reused_buffers(self):
        adapter = DynamicCP(self.config, self.capacity, "test", 2048, 1)
        state = _state()
        adapter.prepare(state, 8)
        self.assertEqual(adapter.validate_dispatch(state.num_scheduled_tokens, state.is_prefilling_np), 72)
        state.num_scheduled_tokens[0] += 1
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            adapter.validate_dispatch(state.num_scheduled_tokens, state.is_prefilling_np)
        self.assertIsNone(adapter.pending)
        state = _state()
        adapter.prepare(state, 8)
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            adapter.validate_dispatch(state.num_scheduled_tokens, state.is_prefilling_np[:0])


class TestDynamicRuntime(TestCase):
    def setUp(self):
        pc = SimpleNamespace(
            prefill_context_parallel_size=8,
            tensor_parallel_size=1,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            nnodes=1,
            use_ubatching=False,
            enable_expert_parallel=True,
            pcp_shard_decode_requests=True,
        )
        model = SimpleNamespace(
            enforce_eager=True,
            runner_type="generate",
            is_multimodal_model=False,
            enable_prompt_embeds=False,
            is_hybrid=False,
            is_encoder_decoder=False,
            architecture="decoder",
            dtype="bf16",
            quantization=None,
            max_model_len=65536,
            hf_text_config=SimpleNamespace(index_topk=64, hidden_size=256, num_experts_per_tok=4),
        )
        self.vc = SimpleNamespace(
            parallel_config=pc,
            model_config=model,
            speculative_config=None,
            kv_transfer_config=None,
            lora_config=None,
            cache_config=SimpleNamespace(cache_dtype="auto"),
            attention_config=SimpleNamespace(hisparse_config=None, indexer_kv_dtype="auto"),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        )

    def test_runtime_exclusions(self):
        vc = self.vc
        self.assertIsNone(unsupported_reason(vc))
        for obj, attr, value in (
            (vc.parallel_config, "nnodes", 2),
            (vc.parallel_config, "decode_context_parallel_size", 2),
            (vc.parallel_config, "tensor_parallel_size", 2),
            (vc.parallel_config, "pipeline_parallel_size", 2),
            (vc.parallel_config, "data_parallel_size", 2),
            (vc.parallel_config, "prefill_context_parallel_size", 16),
            (vc.parallel_config, "use_ubatching", True),
            (vc.model_config, "is_multimodal_model", True),
            (vc.model_config, "enable_prompt_embeds", True),
            (vc.model_config, "is_hybrid", True),
            (vc.model_config, "enforce_eager", False),
            (vc, "speculative_config", object()),
            (vc, "kv_transfer_config", object()),
            (vc, "lora_config", object()),
            (vc.attention_config, "hisparse_config", object()),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, value):
                self.assertIsNotNone(unsupported_reason(vc))

    def test_real_layer_topk_and_buffer_limits_are_part_of_runtime_identity(self):
        class SFA:
            pass

        class Indexer:
            topk_tokens = 64
            n_head, head_dim = 8, 32
            enable_sparse_li_c8 = enable_sparse_li_c4 = False
            num_cache_tensors = 1
            k_cache = SimpleNamespace(prefix="indexer.k_cache", cache_enabled=True)

        class Impl:
            use_pcp = True
            supports_dense_mha_prefill = skip_topk = uses_packed_sfa_main_cache = False
            indexer = SimpleNamespace(impl=Indexer())
            num_heads, kv_lora_rank, qk_rope_head_dim = 8, 32, 16
            q_lora_rank, qk_nope_head_dim, v_head_dim = 32, 16, 32
            topk_indices_buffer = np.empty((772, 64), dtype=np.int32)
            kv_sharing_target_layer_name = None
            _parallel_o_proj = None
            preprocess_type = "unfused"

        # Top-k reuse and cross-layer KV sharing require different capabilities.
        reuse = Impl()
        reuse.skip_topk = True
        reuse.indexer = None
        layers = {"attn": SimpleNamespace(impl=Impl()), "reuse": SimpleNamespace(impl=reuse)}
        self.vc.compilation_config = SimpleNamespace(static_forward_context=layers)
        spec = SimpleNamespace(block_size=128, dtype="bf16", head_size=48, num_kv_heads=1, scale_dtype="fp16")
        builder = SimpleNamespace(_rope_capacity=1088, _max_num_reqs=63, _slot_capacity=4001)
        groups = [
            SimpleNamespace(
                backend=b,
                layer_names=["attn", "reuse"] if b is SFA else ["indexer.k_cache"],
                kv_cache_spec=spec,
                kernel_block_size=128,
                kernel_block_table=np.empty((1, 50, 1)),
                metadata_builders=[builder] if b is Indexer else [SimpleNamespace()],
            )
            for b in (SFA, Indexer)
        ]
        config = SimpleNamespace(
            enable_pcp_o_proj_weight_sharding=True,
            enable_fused_mc2=0,
            enable_prefill_mc2=False,
            _megamoe_supported=False,
            megamoe_shared_expert_fusion=False,
            mega_moe_max_tokens=0,
            kvpp_config=SimpleNamespace(size=1),
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
        )
        runner = SimpleNamespace(
            vllm_config=self.vc,
            model_config=self.vc.model_config,
            attn_groups=[groups],
            ascend_config=config,
            input_buffers=SimpleNamespace(max_num_tokens=8192, max_num_reqs=64),
        )
        manager = SimpleNamespace(
            _local_block_tables=(np.empty((64, 1)),),
            _gathered_kv_slot_mappings=np.empty((2, 4096)),
            _global_batch_slot_mappings=np.empty((2, 8192)),
            _hidden_restore_idx_buffer=np.empty(7000),
            input_buffers=runner.input_buffers,
            pcp_world_size=8,
            _moe_is_padding=np.empty(4000),
        )
        cap = _capacity(runner, manager, 1116)
        self.assertEqual(cap, Capacity(1088, 50, 4000, 1088, max_global_rows=7000))
        with patch.object(manager, "_global_batch_slot_mappings", np.empty((2, 3000))):
            self.assertEqual(_capacity(runner, manager, 1116), replace(cap, max_global_rows=3000))
        mc2 = SimpleNamespace(use_cann_megamoe=lambda _: True, get_mc2_tokens_capacity=lambda: 512)
        with (
            patch.dict("sys.modules", {"vllm_ascend.ascend_forward_context": mc2}),
            patch.object(config, "enable_fused_mc2", 1),
            patch.object(config, "mega_moe_max_tokens", 4096),
        ):
            self.assertEqual(_capacity(runner, manager, 1116), Capacity(512, 50, 1024, 512, max_global_rows=7000))
        info = _sfa_spec(runner, SFA, Indexer, Impl)
        self.assertEqual(info["top_k"], 64)
        self.assertEqual(info["topk_rows"], 772)
        key = _runtime_key(info, cap, "PR", (), ())
        self.assertNotEqual(key, _runtime_key(info, cap, "DT", (), ()))
        for obj, attr, value in (
            (Impl, "v_head_dim", 64),
            (spec, "scale_dtype", "fp32"),
            (self.vc.cache_config, "cache_dtype", "int8"),
            (self.vc.parallel_config, "pcp_shard_decode_requests", False),
            (config, "enable_prefill_mc2", True),
            (config, "_megamoe_supported", True),
            (config, "megamoe_shared_expert_fusion", True),
            (config, "mega_moe_max_tokens", 4096),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, value):
                changed = _sfa_spec(runner, SFA, Indexer, Impl)
                self.assertNotEqual(key, _runtime_key(changed, cap, "PR", (), ()))
        for obj, attr, value, message in (
            (Indexer, "topk_tokens", 32, "top-k"),
            (groups[0], "backend", object, "backend"),
            (groups[1], "metadata_builders", [], "capacity"),
            (groups[1], "metadata_builders", [SimpleNamespace(_rope_capacity=64)], "capacity"),
            (groups[1], "layer_names", ["other"], "mismatched"),
            (Indexer.k_cache, "cache_enabled", False, "disabled"),
            (reuse, "topk_indices_buffer", None, "missing shared top-k"),
            (reuse, "topk_indices_buffer", np.empty((772, 32)), "buffer shape"),
            (reuse, "kv_sharing_target_layer_name", "attn", "KV sharing"),
            (config.kvpp_config, "size", 8, "KVPP"),
            (config.sparse_kv_offload_config, "enabled", True, "offload"),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, value), self.assertRaisesRegex(ValueError, message):
                _sfa_spec(runner, SFA, Indexer, Impl)
