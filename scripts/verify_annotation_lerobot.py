"""Run with LeRobot 0.4.2 in a separate environment, after an explicit export.

HF_HUB_OFFLINE=1 python scripts/verify_annotation_lerobot.py /path/to/export
This checks real frame decoding and action-window batching, not policy quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    meta = LeRobotDatasetMetadata("local/annotation-export", root=args.dataset)
    dataset = LeRobotDataset(
        "local/annotation-export",
        root=args.dataset,
        video_backend="pyav",
        delta_timestamps={"action": [i / meta.fps for i in range(8)]},
    )
    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    assert batch["action"].shape[:2] == (2, 8)
    assert torch.isfinite(batch["action"]).all()
    assert torch.isfinite(batch["observation.state"]).all()
    assert len(batch["task"]) == 2 and all(batch["task"])
    for camera in meta.video_keys:
        assert batch[camera].ndim == 4 and batch[camera].shape[1] == 3
        assert torch.isfinite(batch[camera]).all()
        assert camera in meta.stats, f"Missing normalization statistics for {camera}"
    print(
        f"PASS: {len(dataset)} frames; {len(meta.video_keys)} cameras; "
        f"action batch {tuple(batch['action'].shape)}; language and RGB stats loaded."
    )


if __name__ == "__main__":
    main()
