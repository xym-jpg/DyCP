# Imports below bind the test module namespace after installing platform doubles.
# ruff: noqa: F401, E402
"""Local CPU runner using real vLLM PCP host classes and AscendPCPManager.
Stub the import-time platform graph only. The tests patch the H2D/all-gather
device calls and block-table slot computation themselves."""

from __future__ import annotations

import ast
import enum
import logging
import sys
import types
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import MagicMock, patch

base = Path(__file__).resolve().parents[1]
repo = base.parent / "vllm-ascend"

import numpy as np
import pytest
import torch

torch.set_num_threads(1)


def module(name, **kw):
    mod = sys.modules.get(name)
    if mod is None:
        mod = sys.modules[name] = types.ModuleType(name)
        mod.__path__ = [str(repo.joinpath(*name.split(".")))]
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(module(parent), child, mod)
    mod.__dict__.update(kw)
    return mod


def load(name, path, *names, **bindings):
    mod = module(name, **bindings)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if names:
        tree.body = [n for n in tree.body if getattr(n, "name", "") in names]
        assert set(names) == {n.name for n in tree.body}
    exec(compile(tree, str(path), "exec"), mod.__dict__)
    return mod


class CUDAGraphMode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3
    FULL_AND_PIECEWISE = 4


@dataclass
class ParallelConfig:
    prefill_context_parallel_size: int = 1
    decode_context_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    cp_kv_cache_interleave_size: int = 1
    enable_expert_parallel: bool = False

    @property
    def pcp_shard_decode_requests(self):
        return self.prefill_context_parallel_size > 1 and self.decode_context_parallel_size == 1


def no_device(*args, **kwargs):
    raise RuntimeError("unexpected device operation in CPU harness")


module("vllm.config", CUDAGraphMode=CUDAGraphMode, VllmConfig=object, ParallelConfig=ParallelConfig)
module("vllm.distributed.parallel_state", get_dcp_group=no_device, get_pcp_group=no_device)
module("vllm.distributed", get_pcp_group=no_device)
module("vllm.platforms", current_platform=None)
module("vllm.logger", logger=logging.getLogger("test"), init_logger=logging.getLogger)
module("vllm.utils.torch_utils", async_tensor_h2d=no_device)
load(
    "vllm.v1.attention.backends.utils",
    base.parent / "vllm/vllm/v1/attention/backends/utils.py",
    "get_dcp_local_seq_lens",
    torch=torch,
    PAD_SLOT_ID=-1,
)
module("vllm.v1.kv_cache_interface", KVCacheConfig=object)
module("vllm.v1.worker.utils", AttentionGroup=object)
module("vllm.v1.worker.gpu.block_table", BlockTables=object)
GP = "vllm.v1.worker.gpu."
IB = load(
    GP + "input_batch",
    base.parent / "vllm/vllm/v1/worker/gpu/input_batch.py",
    "InputBuffers",
    "InputBatch",
    torch=torch,
    np=np,
    dataclass=dataclass,
    random_uuid=uuid.uuid4,
)
InputBatch = IB.InputBatch
InputBuffers = IB.InputBuffers
cg = load(
    GP + "cudagraph_utils",
    base.parent / "vllm/vllm/v1/worker/gpu/cudagraph_utils.py",
    "BatchExecutionDescriptor",
    dataclass=dataclass,
    CUDAGraphMode=CUDAGraphMode,
)
BatchExecutionDescriptor = cg.BatchExecutionDescriptor
up = load(GP + "pcp_manager", base.parent / "vllm/vllm/v1/worker/gpu/pcp_manager.py")
PCPManager = up.PCPManager
vllm_model_runner = load(
    GP + "model_runner",
    base.parent / "vllm/vllm/v1/worker/gpu/model_runner.py",
    "BatchReqState",
    NamedTuple=NamedTuple,
    np=np,
    pcp=up,
)
asc = repo / "vllm_ascend"
wk = asc / "worker/v2"
AA = "vllm_ascend.worker.v2."
module("vllm_ascend.worker.v2")
load(
    "vllm_ascend.attention.utils",
    asc / "attention/utils.py",
    "apply_prefill_as_decode_mask",
    "has_requests_to_run_as_prefill",
    np=np,
    torch=torch,
)
load("vllm_ascend.utils", asc / "utils.py", "get_max_replicated_pcp_prefill")
module("vllm_ascend.ops.rotary_embedding", update_cos_sin=no_device)
attnstate = enum.Enum("AscendAttentionState", ["PrefillNoCache", "PrefillCacheHit", "DecodeOnly", "ChunkedPrefill"])
load(AA + "attn_utils", wk / "attn_utils.py", "build_attn_state", np=np, AscendAttentionState=attnstate)
aib = load(
    AA + "input_batch",
    wk / "input_batch.py",
    "AscendInputBatch",
    "AscendInputBuffers",
    np=np,
    torch=torch,
    dataclass=dataclass,
    InputBatch=InputBatch,
    InputBuffers=InputBuffers,
)
AscendInputBatch = aib.AscendInputBatch
AscendInputBuffers = aib.AscendInputBuffers
build_pcp_ordered_slot_mapping = load(
    "vllm_ascend.attention.context_parallel.common_cp",
    asc / "attention/context_parallel/common_cp.py",
    "build_pcp_ordered_slot_mapping",
    torch=torch,
).build_pcp_ordered_slot_mapping
from vllm_ascend.worker.v2.dynamic_cp.adapter import DynamicCP
from vllm_ascend.worker.v2.dynamic_cp.config import DynamicCPConfig
from vllm_ascend.worker.v2.dynamic_cp.layout import build_plan, native_peak
from vllm_ascend.worker.v2.dynamic_cp.policy import Capacity
from vllm_ascend.worker.v2.dynamic_cp.types import StepSnapshot
from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager

tests_path = repo / "tests/ut/worker/test_pcp_manager_v2.py"
tree = ast.parse(tests_path.read_text(encoding="utf-8"))
names = {
    "test_dcp_prefill_chunks_keep_indexer_charge_rank_invariant",
    "test_dcp_short_prefill_partition_restores_mixed_batch_and_writes_kv_once",
    "_input_batch_fields",
    "_mock_async_copy_to_cpu",
    "_make_pcp_config",
    "_partition_batch",
    "_make_factory_pcp_manager",
    "_make_policy_batch",
    "_cpu_block_tables",
    "test_pcp_short_prefill_dispatch_mask_does_not_leak_between_steps",
    "test_dispatch_rejects_override_with_different_request_shape",
    "test_partition_refreshes_restore_and_write_indices_across_steps",
    "test_partition_slot_mappings_and_refresh",
    "_make_slot_mapping_case",
    "_expected_gathered_slots",
}
tree.body = [
    n
    for n in tree.body
    if isinstance(n, ast.FunctionDef) and (n.name.startswith(("_dynamic_", "test_dynamic_")) or n.name in names)
]
exec(compile(tree, str(tests_path), "exec"), globals())


# UT fixtures map Ascend H2D to equivalent CPU copies.
sys.modules[AA + "pcp_manager"].async_tensor_h2d = globals()["_mock_async_copy_to_cpu"]
