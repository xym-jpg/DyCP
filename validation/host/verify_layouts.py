"""Cross-check the production layouts and upstream PCP host mappings."""

import random

import manager_host as host
import numpy as np
import torch

from vllm_ascend.worker.v2.dynamic_cp.adapter import Pending
from vllm_ascend.worker.v2.dynamic_cp.layout import build_plan, native_peak, validate_plan
from vllm_ascend.worker.v2.dynamic_cp.types import StepSnapshot

host.up.async_tensor_h2d = host._mock_async_copy_to_cpu
rng = random.Random(20261224)
trials = 0
for width in (2, 4, 8, 16):
    manager = host.AscendPCPManager(width, 0, torch.device("cpu"), shard_decode_requests=True)
    manager._dynamic_cp = host.DynamicCP(
        host.DynamicCPConfig(mode="force_rs"), host.Capacity(8192, 128, 8192 * width, 8192), "cpu", 2048, 0
    )
    for case in range(150):
        n = rng.randint(1, 32)
        q = np.array(
            [rng.choice([0, 1, 16, 17, 18, 19, 32, 33, rng.randrange(2, 512)]) for _ in range(n)],
            dtype=np.int32,
        )
        h = np.array([rng.choice([0, 64, 1024, 8192, 131072]) for _ in range(n)], dtype=np.int32)
        step = StepSnapshot(case, tuple(map(str, range(n))), tuple(q), tuple(h), width)
        offsets = np.append(0, np.cumsum(q))
        phase = np.ones(n, dtype=np.bool_)
        native = build_plan(step, "native")
        assert native.max_rows == native_peak(step) == manager.get_num_tokens_for_dispatch(q, phase)
        for rank in range(width):
            assert native.chunks_by_rank[rank] == tuple(manager._iter_rank_chunks(rank, q, phase))
        for name in ("native", "rotate", "rs"):
            plan = build_plan(step, name)
            validate_plan(step, plan)
            if name != "native":
                manager._dynamic_cp.pending = Pending(step, plan, tuple(range(n)))
            for stride in (plan.max_rows, plan.max_rows + 7):
                segments, counts = manager._build_batch_layout(q, h, phase, offsets, padded_num_tokens=stride)
                assert tuple(counts) == plan.rank_real_rows
                gathered = np.full(stride * width, -1, dtype=np.int64)
                for rank, chunks in enumerate(plan.chunks_by_rank):
                    cursor = rank * stride
                    assert len(chunks) == len(segments[rank])
                    for (i, start, length), segment in zip(chunks, segments[rank]):
                        lo = start + offsets[i]
                        assert segment.global_batch_req_idx == i and segment.global_batch_slice == slice(
                            lo, lo + length
                        )
                        gathered[cursor : cursor + length] = np.arange(lo, lo + length)
                        cursor += length
                mask = manager._gathered_kv_write_mask.numpy()
                assert np.array_equal(mask, gathered >= 0)
                assert np.array_equal(manager._padded_gather_idx.numpy()[mask], gathered[mask])
                assert np.array_equal(gathered[manager._hidden_restore_idx.numpy()], np.arange(sum(step.q)))
                trials += 1
            manager._dynamic_cp.pending = None
print(f"PASS: {trials} host mappings, 600 snapshots, PCP 2/4/8/16, native/rotate/RS, exact and padded widths.")
