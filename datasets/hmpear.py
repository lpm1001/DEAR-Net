"""HmPEAR dataset loader for clip-level point-cloud action recognition.

Reference: HmPEAR: A Dataset for Human Pose Estimation and Action Recognition
(ACM MM 2024, http://www.lidarhumanmotion.net/hmpear/).

This loader treats the task as a clip-classification problem (40 action classes),
matching the interface used by ``datasets/active.py``. It only consumes the
**point-cloud** modality so the existing ACTIVE-PC backbone can be reused.

Expected on-disk layout (after running ``scripts/prepare_hmpear.py``)::

    <root>/clips/<session>/<clip_id>.pkl   # list[N x 3] frames (human point cloud)
    <root>/hmpear_train.list               # meta: "<session>/<clip_id> <nframes> <class_id>"
    <root>/hmpear_test.list
    <root>/hmpear_classes.txt              # one class name per line (length = num_classes)

The ``<clip_id>.pkl`` file is a Python list whose ``i``-th element is a
``(N_i, 3)`` ``numpy.ndarray`` (or ``torch.Tensor``) holding the human point
cloud of frame ``i`` in metric coordinates (after ground removal & cropping
exactly like SLOPER4D / HmPEAR's ``process_human_points.py`` does).

If your raw HmPEAR release stores frames as ``.pcd`` / ``.npy`` / inside a
``*_labels.pkl``, use ``scripts/prepare_hmpear.py`` to convert it into the
above layout.

Usage::

    from datasets.hmpear import HmPEARDataset
    ds = HmPEARDataset(root='/path/to/HmPEAR/processed',
                       split='train', frames_per_clip=12, num_points=768)
"""

from __future__ import annotations

import os
import joblib
import numpy as np
import torch
from torch.utils.data import Dataset


def _normalize_clip(clip: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Center & unit-sphere normalize a (T, N, 3) clip — matches active.py."""
    pc = clip.view(-1, 3)
    centroid = pc.mean(dim=0)
    pc = pc - centroid
    m = torch.max(torch.sqrt(torch.sum(pc ** 2, dim=1)))
    if m < epsilon:
        m = torch.tensor(epsilon)
    return (clip - centroid) / m


class HmPEARDataset(Dataset):
    """HmPEAR clip-classification dataset (point cloud modality)."""

    def __init__(
        self,
        root: str,
        split: str = 'train',
        frames_per_clip: int = 12,
        step_between_clips: int = 1,
        num_points: int = 768,
        meta_file: str | None = None,
        classes_file: str | None = None,
        train: bool | None = None,  # accepted for symmetry with ACTIVE
    ) -> None:
        super().__init__()

        if train is not None:
            split = 'train' if train else 'test'
        assert split in ('train', 'test'), split

        if meta_file is None:
            meta_file = os.path.join(root, f'hmpear_{split}.list')
        if classes_file is None:
            classes_file = os.path.join(root, 'hmpear_classes.txt')

        if not os.path.exists(meta_file):
            raise FileNotFoundError(
                f'HmPEAR meta file not found: {meta_file}. '
                'Run scripts/prepare_hmpear.py first.'
            )
        if not os.path.exists(classes_file):
            raise FileNotFoundError(
                f'HmPEAR classes file not found: {classes_file}.'
            )

        with open(classes_file, 'r') as f:
            self.class_names = [ln.strip() for ln in f if ln.strip()]
        self.num_classes = len(self.class_names)
        if self.num_classes == 0:
            raise ValueError(f'Empty classes file: {classes_file}')

        self.clips_root = root
        self.frames_per_clip = frames_per_clip
        self.step_between_clips = step_between_clips
        self.num_points = num_points
        self.train = (split == 'train')

        self.videos: list[str] = []
        self.labels: list[int] = []
        self.index_map: list[tuple[int, int]] = []
        index = 0
        with open(meta_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                rel_path, nframes_meta, label = parts[0], int(parts[1]), int(parts[2])
                if not (0 <= label < self.num_classes):
                    raise ValueError(
                        f'Label {label} out of range [0,{self.num_classes}) in {meta_file}'
                    )

                clip_path = os.path.join(root, 'clips', rel_path + '.pkl')
                if not os.path.exists(clip_path):
                    continue
                if nframes_meta < 5:
                    continue

                if nframes_meta < frames_per_clip:
                    self.index_map.append((index, 0))
                else:
                    last = nframes_meta - step_between_clips * (frames_per_clip - 1)
                    for t in range(0, last, step_between_clips):
                        self.index_map.append((index, t))

                self.videos.append(clip_path)
                self.labels.append(label)
                index += 1

        if not self.labels:
            raise ValueError(
                f'No HmPEAR samples found under {root} / split={split}. '
                'Check meta file paths.'
            )

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx):
        index, t = self.index_map[idx]
        video_path = self.videos[index]
        try:
            video = joblib.load(video_path)
        except Exception:
            return None

        label = self.labels[index]
        total_frames = len(video)
        required_frames = self.frames_per_clip
        step = self.step_between_clips

        clip = []
        for i in range(required_frames):
            frame_idx = t + i * step
            if frame_idx < total_frames:
                p = torch.as_tensor(np.asarray(video[frame_idx])).float()
            else:
                if total_frames > 0:
                    if frame_idx - (total_frames - 1) <= 1:
                        p = torch.as_tensor(np.asarray(video[-1])).float()
                    elif t < total_frames:
                        p = torch.as_tensor(np.asarray(video[t])).float()
                    else:
                        p = torch.zeros((self.num_points, 3))
                else:
                    p = torch.zeros((self.num_points, 3))
            # Keep only XYZ even if extra channels are present.
            if p.dim() == 2 and p.shape[-1] > 3:
                p = p[:, :3]
            clip.append(p)

        for i in range(len(clip)):
            p = clip[i]
            if p.shape[0] >= self.num_points:
                r = torch.randperm(p.shape[0])[:self.num_points]
                clip[i] = p[r, :]
            elif p.shape[0] == 0:
                clip[i] = torch.zeros((self.num_points, 3))
            else:
                repeat, residue = divmod(self.num_points, p.shape[0])
                r = torch.cat([
                    torch.arange(p.shape[0]).repeat(repeat),
                    torch.randint(0, p.shape[0], (residue,)),
                ])
                clip[i] = p[r, :]

        clip = _normalize_clip(torch.stack(clip))
        if self.train:
            scales = torch.FloatTensor(3).uniform_(0.9, 1.1)
            clip = clip * scales

        return clip.float(), label, index
