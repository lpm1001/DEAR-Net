"""JRDB-Act dataset loader for clip-level point-cloud action recognition.

Reference: JRDB-Act: A Large-scale Dataset for Spatio-temporal Action,
Social Group and Activity Detection (CVPR 2022).
Project: https://jrdb.erc.monash.edu/  (registration required to download)

JRDB-Act is fundamentally a **multi-person, multi-label spatio-temporal
action detection** benchmark on 26 individual-action classes, evaluated on key-frames
sampled at 1 Hz (every 15-th frame). To make it usable with this repo's
clip-classification pipeline (single label per clip), we follow the common
"per-track clip classification" reduction used by many follow-up works:

    1.  For every annotated track-id in a sequence, gather the key-frames
        where that person is visible together with their action labels.
    2.  Build short LiDAR clips of ``frames_per_clip`` frames *centered* on
        each annotated key-frame, cropping the LiDAR point cloud to the
        person's 3D bounding box (loose 1.2x expansion).
    3.  For multi-label samples we either:
          - ``label_mode='primary'`` (default): keep the first (most
            prevalent) action of the box, dropping ambiguous samples — this
            yields a vanilla single-label classification setting.
          - ``label_mode='multi'``: return a multi-hot vector instead of an
            int label (requires switching the loss to BCEWithLogits).

Expected on-disk layout (after running ``scripts/prepare_jrdb_act.py``)::

    <root>/clips/<sequence>/<track_id>__<keyframe>.pkl
         # list of (N_i, 3) numpy arrays, the cropped human point cloud
    <root>/jrdb_train.list
    <root>/jrdb_val.list
         # each line: "<sequence>/<track_id>__<keyframe> <nframes> <label>"
         # for label_mode='multi' the label column is a comma-joined list,
         # e.g. "1,2,7"
    <root>/jrdb_classes.txt
         # one of the 26 JRDB-Act action names per line.

You can produce this layout from the official JRDB release (which contains
``pointclouds/upper_velodyne/*.pcd``, ``pointclouds/lower_velodyne/*.pcd``
and the ``Action&Social_grouping_eval`` annotation files) using the
provided script ``scripts/prepare_jrdb_act.py``.
"""

from __future__ import annotations

import os
import joblib
import numpy as np
import torch
from torch.utils.data import Dataset


def _normalize_clip(clip: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    pc = clip.view(-1, 3)
    centroid = pc.mean(dim=0)
    pc = pc - centroid
    m = torch.max(torch.sqrt(torch.sum(pc ** 2, dim=1)))
    if m < epsilon:
        m = torch.tensor(epsilon)
    return (clip - centroid) / m


class JRDBActDataset(Dataset):
    """JRDB-Act per-track clip classification (point cloud modality)."""

    def __init__(
        self,
        root: str,
        split: str = 'train',
        frames_per_clip: int = 12,
        step_between_clips: int = 1,
        num_points: int = 768,
        label_mode: str = 'primary',  # 'primary' | 'multi'
        meta_file: str | None = None,
        classes_file: str | None = None,
        train: bool | None = None,
    ) -> None:
        super().__init__()

        if train is not None:
            split = 'train' if train else 'val'
        assert split in ('train', 'val'), split
        assert label_mode in ('primary', 'multi'), label_mode

        if meta_file is None:
            meta_file = os.path.join(root, f'jrdb_{split}.list')
        if classes_file is None:
            classes_file = os.path.join(root, 'jrdb_classes.txt')

        if not os.path.exists(meta_file):
            raise FileNotFoundError(
                f'JRDB-Act meta file not found: {meta_file}. '
                'Run scripts/prepare_jrdb_act.py first.'
            )
        if not os.path.exists(classes_file):
            raise FileNotFoundError(
                f'JRDB-Act classes file not found: {classes_file}.'
            )

        with open(classes_file, 'r') as f:
            self.class_names = [ln.strip() for ln in f if ln.strip()]
        self.num_classes = len(self.class_names)

        self.label_mode = label_mode
        self.clips_root = root
        self.frames_per_clip = frames_per_clip
        self.step_between_clips = step_between_clips
        self.num_points = num_points
        self.train = (split == 'train')

        self.videos: list[str] = []
        self.labels = []  # int (primary) or list[int] (multi)
        self.index_map: list[tuple[int, int]] = []
        index = 0
        with open(meta_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                rel_path, nframes_meta, raw_label = parts[0], int(parts[1]), parts[2]

                if label_mode == 'primary':
                    label = int(raw_label)
                    if not (0 <= label < self.num_classes):
                        raise ValueError(
                            f'Label {label} out of range in {meta_file}'
                        )
                else:
                    label = [int(x) for x in raw_label.split(',') if x.strip()]
                    label = sorted(set(label))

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
                f'No JRDB-Act samples found under {root} / split={split}.'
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

        if self.label_mode == 'multi':
            multi_hot = torch.zeros(self.num_classes)
            for c in label:
                multi_hot[c] = 1.0
            return clip.float(), multi_hot, index

        return clip.float(), label, index
