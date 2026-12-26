import logging
import sys
import types
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
repo = root.parent / "vllm-ascend"
sys.path.insert(0, str(repo))
sys.modules["vllm_ascend.logger"] = types.ModuleType("vllm_ascend.logger")
sys.modules["vllm"] = types.ModuleType("vllm")
v = sys.modules["vllm.logger"] = types.ModuleType("vllm.logger")
v.logger = logging.getLogger("test")
tests = unittest.defaultTestLoader.discover(str(repo / "tests" / "ut" / "worker"), pattern="test_dynamic_cp*.py")
sys.exit(not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful())
