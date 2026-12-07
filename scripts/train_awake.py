"""Run ``royalelearn train`` while asking Windows not to sleep.

Uses ``SetThreadExecutionState``, a per-process request that ends when this process exits;
no power settings are changed. The display may still turn off. On other platforms it just runs
the command.

    python scripts/train_awake.py --config configs/royalelearn/p2_hog_v1.json [train args...]
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def main() -> int:
    exe = Path(sys.executable).with_name("royalelearn.exe" if sys.platform == "win32" else "royalelearn")
    awake = sys.platform == "win32"
    if awake:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        return subprocess.call([str(exe), "train", *sys.argv[1:]])
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


if __name__ == "__main__":
    raise SystemExit(main())
