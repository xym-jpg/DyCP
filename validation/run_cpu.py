"""Run the host tests in separate Python processes. No vLLM or NPU install needed."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gloo", action="store_true", help="Also run eight local CPU workers")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONDONTWRITEBYTECODE="1")
    commands = [
        ["validation/host/check_config.py"],
        ["validation/host/planner_host.py"],
        ["-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider", "validation/host/manager_host.py"],
        ["-m", "unittest", "discover", "-s", "validation", "-v"],
        ["validation/host/verify_layouts.py"],
    ]
    if args.gloo:
        commands.append(["validation/host/group_cpu.py"])
    for command in commands:
        print("Running", *command, flush=True)
        subprocess.run([sys.executable, "-B", *command], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
