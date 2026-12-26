# Install the platform stubs before importing the typed configuration.
# ruff: noqa: E402
import dataclasses
import logging
import sys
import types
from pathlib import Path

root = Path(__file__).resolve().parents[1]
repo = root.parent / "vllm-ascend"
sys.path.insert(0, str(repo))
for k in [
    "vllm_ascend.logger",
    "vllm",
    "vllm.logger",
    "vllm.utils",
    "vllm.utils.math_utils",
    "vllm_ascend._build_info",
]:
    sys.modules[k] = types.ModuleType(k)
sys.modules["vllm_ascend._build_info"].__device_type__ = "A5"
sys.modules["vllm.logger"].logger = logging.getLogger("test")
sys.modules["vllm.utils.math_utils"].cdiv = lambda n, d: (n + d - 1) // d
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.worker.v2.dynamic_cp.config import DynamicCPConfig

a = AscendConfig(sparse_kv_offload_config=None)
assert a.dynamic_cp.mode == "off"
for m in ("shadow", "off", "force_native", "force_rotate", "force_rs", "auto"):
    b = AscendConfig(sparse_kv_offload_config=None, dynamic_cp={**dataclasses.asdict(DynamicCPConfig()), "mode": m})
    assert b.dynamic_cp.mode == m and type(b.dynamic_cp) is DynamicCPConfig
for bad in ({"mode": "invalid"}, {"not_a_key": 1}, {"rs_sync": "deferred"}, {"verify_plan": 1}):
    try:
        AscendConfig(sparse_kv_offload_config=None, dynamic_cp=bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)
print("AscendConfig: typed dynamic_cp modes, validation, defaults passed")
