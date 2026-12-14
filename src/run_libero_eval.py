"""Windows-compatible wrapper around lerobot-eval for LIBERO evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import win_robosuite_compat

win_robosuite_compat.apply()

import torch  # noqa: E402
from lerobot.scripts.lerobot_eval import main as lerobot_eval_main  # noqa: E402


def main() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        lerobot_eval_main()
    finally:
        if torch.cuda.is_available():
            alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
            reserved_mb = torch.cuda.max_memory_reserved() / (1024**2)
            print(
                f"[VRAM] peak_allocated_mb={alloc_mb:.2f} ({alloc_mb / 1024:.3f} GiB) | "
                f"peak_reserved_mb={reserved_mb:.2f} ({reserved_mb / 1024:.3f} GiB)"
            )


if __name__ == "__main__":
    main()
