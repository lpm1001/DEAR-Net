import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import math
import os
import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

import point_utils
from typing import List
from knn_cuda import KNN
from timm.models.layers import DropPath
from einops import rearrange, repeat
from typing import List, Dict

class MultilevelConv(nn.Module):
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0]
                 ):

        super().__init__()

        self.in_planes = in_planes
        self.mlp_planes = mlp_planes
        self.mlp_batch_norm = mlp_batch_norm
        self.mlp_activation = mlp_activation

        self.r, self.k = spatial_kernel_size
        self.spatial_stride = spatial_stride

        self.temporal_kernel_size = temporal_kernel_size
        self.temporal_stride = temporal_stride
        self.temporal_padding = temporal_padding
        self.temporal_padding_mode = temporal_padding_mode

        self.operator = operator
        self.spatial_pooling = spatial_pooling
        self.temporal_pooling = temporal_pooling

        # Convolution layers for displacement
        conv_d = [nn.Conv2d(in_channels=4, out_channels=mlp_planes[0], kernel_size=1, stride=1, padding=0, bias=bias)]
        if mlp_batch_norm[0]:
            conv_d.append(nn.BatchNorm2d(num_features=mlp_planes[0]))
        if mlp_activation[0]:
            conv_d.append(nn.ReLU(inplace=True))
        self.conv_d = nn.Sequential(*conv_d)

        # Convolution layers for features if in_planes != 0
        if in_planes != 0:
            conv_f = [nn.Conv2d(in_channels=in_planes, out_channels=mlp_planes[0], kernel_size=1, stride=1, padding=0, bias=bias)]
            if mlp_batch_norm[0]:
                conv_f.append(nn.BatchNorm2d(num_features=mlp_planes[0]))
            if mlp_activation[0]:
                conv_f.append(nn.ReLU(inplace=True))
            self.conv_f = nn.Sequential(*conv_f)

        # MLP layers
        mlp = []
        for i in range(1, len(mlp_planes)):
            if mlp_planes[i] != 0:
                mlp.append(nn.Conv2d(in_channels=mlp_planes[i-1], out_channels=mlp_planes[i], kernel_size=1, stride=1, padding=0, bias=bias))
            if mlp_batch_norm[i]:
                mlp.append(nn.BatchNorm2d(num_features=mlp_planes[i]))
            if mlp_activation[i]:
                mlp.append(nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(*mlp)
        self.scale_xyz = torch.nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))



    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        """
        Args:
            xyzs: torch.Tensor
                 (B, T, N, 3) tensor of sequence of the xyz coordinates
            features: torch.Tensor
                 (B, T, C, N) tensor of sequence of the features
        """
        device = xyzs.device

        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConv: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConv: Temporal length error!"

        # Split temporal frames
        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]  # List of (B, N, 3)
        


        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for i in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for i in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for i in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for i in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]  # List of (B, C, N)

            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for i in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for i in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for i in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for i in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        # Initialize lists for new_xyzs and new_features per level
        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}

        npoints_hierarchy = [96, 48, 24]   # Fixed hierarchy for num_points=768
 
        for t in range(self.temporal_kernel_size//2, len(xyzs)-self.temporal_kernel_size//2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size//2, t + self.temporal_kernel_size//2 + 1)

            window_xyz = [xyzs[i] for i in temporal_window]  # List of (B, N, 3)
            window_features = [features[i] for i in temporal_window] if self.in_planes != 0 else None  # List of (B, C, N) or None

            sampled_indices = point_utils.multilevel_neighborhood_sampling(window_xyz[t - temporal_window.start], npoints_hierarchy, k=16, radius=self.r)  # dict with 'level_1', 'level_2', 'level_3'

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key]  # (B, n_points_level)
                sampled_inds = sampled_inds.to(device) 
                sampled_inds = sampled_inds.long()  


                gathered_xyz = window_xyz[t - temporal_window.start].transpose(1, 2).contiguous()  # (B, 3, N)
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)  # (B, 3, n_points_level)
                ).transpose(1, 2).contiguous()  # (B, n_points_level, 3)

                new_xyzs_levels[level].append(sampled_xyz)

                # Spatial anchor points
                anchor_xyz_flipped = sampled_xyz.transpose(1, 2).contiguous()  # (B, 3, n_points_level)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)  # (B, n_points_level, 3, 1)

                # Initialize feature list for this level
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]  # (B, N, 3)

                    scaling = self.scale_xyz.to(device)  # (1, 1, 3)

                    # Apply EEQ (Elastic Ellipse Query) scaling
                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)  # (B, n_points_level, k)
 
                    idx = idx.int().to(device)
            
                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()  # (B, 3, N)
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)  # (B, 3, n_points_level, k)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()  # (B, 3, n_points_level, k)
                    t_displacement = torch.ones(
                        (xyz_displacement.size()[0], 1, xyz_displacement.size()[2], xyz_displacement.size()[3]),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)  # (B, 4, n_points_level, k)
                    displacement = self.conv_d(displacement)  # (B, mlp_planes[0], n_points_level, k)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)  # (B, in_planes, n_points_level, k)
                        feature = self.conv_f(neighbor_feature_grouped)  # (B, mlp_planes[0], n_points_level, k)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement  # (B, mlp_planes[0], n_points_level, k)

                    # MLP
                    feature = self.mlp(feature)  # (B, mlp_planes[-1], n_points_level, k)

                    # Spatial Pooling
                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]  # (B, mlp_planes[-1], n_points_level)
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)  # (B, mlp_planes[-1], n_points_level)
                    else:
                        feature = torch.mean(feature, dim=-1)  # (B, mlp_planes[-1], n_points_level)

                    level_features.append(feature)

                # Stack features across temporal window
                level_features = torch.stack(level_features, dim=1)  # (B, T', mlp_planes[-1], n_points_level)

                # Temporal Pooling
                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]  # (B, mlp_planes[-1], n_points_level)
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)  # (B, mlp_planes[-1], n_points_level)
                else:
                    level_features = torch.mean(level_features, dim=1)  # (B, mlp_planes[-1], n_points_level)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)  # (B, num_windows, n_points_level, 3)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)  # (B, num_windows, mlp_planes[-1], n_points_level)

        return final_new_xyzs, final_new_features


class MultilevelConv2(MultilevelConv):
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 candidate_multiplier: int = 2,
                 query_hidden_dim: int = 32,
                 min_scale: float = 0.25,
                 max_scale: float = 4.0,
                 max_rotation: float = math.pi / 4.0,
                 soft_temperature: float = 0.25):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.query_k = max(self.k, self.k * candidate_multiplier)
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.max_rotation = max_rotation
        self.soft_temperature = soft_temperature
        self.knn = KNN(k=self.query_k, transpose_mode=True)

        # Predict anchor-wise metric scales and a residual local rotation.
        self.query_param_net = nn.Sequential(
            nn.Linear(5, query_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(query_hidden_dim, query_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(query_hidden_dim, 6)
        )

    def _split_and_pad_xyz(self, xyzs: torch.Tensor):
        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]
        return xyzs

    def _split_and_pad_features(self, features: torch.Tensor):
        features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
        features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

        if self.temporal_padding_mode == 'zeros':
            feature_padding = torch.zeros_like(features[0])
            for _ in range(self.temporal_padding[0]):
                features = [feature_padding] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [feature_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                features = [features[0]] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [features[-1]]
        return features

    def _build_sensor_frame(self, anchor_xyz: torch.Tensor) -> torch.Tensor:
        device = anchor_xyz.device
        dtype = anchor_xyz.dtype

        ray_dir = F.normalize(anchor_xyz, dim=-1, eps=1e-6)
        world_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 1, 3)
        alt_up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype).view(1, 1, 3)

        right = torch.cross(world_up.expand_as(ray_dir), ray_dir, dim=-1)
        degenerate = torch.norm(right, dim=-1, keepdim=True) < 1e-4
        alt_right = torch.cross(alt_up.expand_as(ray_dir), ray_dir, dim=-1)
        right = torch.where(degenerate, alt_right, right)
        right = F.normalize(right, dim=-1, eps=1e-6)

        up = torch.cross(ray_dir, right, dim=-1)
        up = F.normalize(up, dim=-1, eps=1e-6)

        return torch.stack([right, up, ray_dir], dim=-1)

    def _axis_angle_to_matrix(self, rotvec: torch.Tensor) -> torch.Tensor:
        theta = torch.norm(rotvec, dim=-1, keepdim=True).clamp_min(1e-6)
        axis = rotvec / theta
        x, y, z = axis.unbind(dim=-1)
        zeros = torch.zeros_like(x)

        k_mat = torch.stack([
            zeros, -z, y,
            z, zeros, -x,
            -y, x, zeros
        ], dim=-1).view(*axis.shape[:-1], 3, 3)

        eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).view(1, 1, 3, 3)
        sin_theta = torch.sin(theta).unsqueeze(-1)
        cos_theta = torch.cos(theta).unsqueeze(-1)
        return eye + sin_theta * k_mat + (1.0 - cos_theta) * torch.matmul(k_mat, k_mat)

    def _gather_grouped(self, grouped_tensor: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return torch.gather(
            grouped_tensor,
            dim=-1,
            index=idx.unsqueeze(1).expand(-1, grouped_tensor.size(1), -1, -1)
        )

    def _sensor_aware_query(self, sampled_xyz: torch.Tensor, neighbor_xyz: torch.Tensor):
        neighbor_xyz = neighbor_xyz.contiguous()
        sampled_xyz = sampled_xyz.contiguous()

        _, candidate_idx = self.knn(neighbor_xyz, sampled_xyz)
        candidate_idx = candidate_idx.int().to(sampled_xyz.device)

        neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
        grouped_xyz = point_utils.grouping_operation(neighbor_xyz_flipped, candidate_idx)
        anchor_xyz = sampled_xyz.transpose(1, 2).contiguous().unsqueeze(-1)
        raw_displacement = grouped_xyz - anchor_xyz

        candidate_distance = torch.sqrt((raw_displacement ** 2).sum(dim=1) + 1e-8)
        anchor_depth = torch.norm(sampled_xyz, dim=-1, keepdim=True)
        local_density = candidate_distance.mean(dim=-1, keepdim=True)
        query_descriptor = torch.cat([sampled_xyz, anchor_depth, local_density], dim=-1)

        query_params = self.query_param_net(query_descriptor)
        scale_delta = torch.tanh(query_params[..., :3])
        rotation_delta = torch.tanh(query_params[..., 3:]) * self.max_rotation

        base_scale = self.scale_xyz.abs().clamp_min(1e-3).expand_as(scale_delta)
        adaptive_scale = torch.clamp(base_scale * torch.exp(scale_delta), self.min_scale, self.max_scale)

        sensor_frame = self._build_sensor_frame(sampled_xyz)
        residual_rotation = self._axis_angle_to_matrix(rotation_delta)
        oriented_frame = torch.matmul(sensor_frame, residual_rotation)

        raw_disp_bn3k = raw_displacement.permute(0, 2, 1, 3).contiguous()
        local_disp_bn3k = torch.einsum(
            'bnij,bnjk->bnik',
            oriented_frame.transpose(-1, -2),
            raw_disp_bn3k
        )
        local_displacement = local_disp_bn3k.permute(0, 2, 1, 3).contiguous()

        weighted_displacement = local_displacement * adaptive_scale.permute(0, 2, 1).unsqueeze(-1)
        ellipsoid_dist2 = (weighted_displacement ** 2).sum(dim=1)

        topk_values, topk_idx = torch.topk(ellipsoid_dist2, k=self.k, dim=-1, largest=False)
        selected_local_disp = self._gather_grouped(local_displacement, topk_idx)
        selected_idx = torch.gather(candidate_idx.long(), dim=-1, index=topk_idx)

        valid_mask = topk_values <= (self.r ** 2)
        fallback_mask = ~valid_mask.any(dim=-1, keepdim=True)
        valid_mask = valid_mask | fallback_mask.expand_as(valid_mask)

        weights = torch.softmax(-topk_values / max(self.soft_temperature, 1e-6), dim=-1)
        weights = weights * valid_mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        return selected_idx.int(), selected_local_disp, weights

    def _spatial_aggregate(self, feature: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        weighted_feature = feature * weights.unsqueeze(1)
        if self.spatial_pooling == 'max':
            return torch.max(weighted_feature, dim=-1)[0]
        if self.spatial_pooling == 'sum':
            return torch.sum(weighted_feature, dim=-1)
        return torch.sum(weighted_feature, dim=-1) / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device
        _, T, _, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConv2: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConv2: Temporal length error!"

        xyzs = self._split_and_pad_xyz(xyzs)
        if self.in_planes != 0:
            features = self._split_and_pad_features(features)

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)
            center_xyz = xyzs[t]

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]
                    idx, local_displacement, weights = self._sensor_aware_query(sampled_xyz, neighbor_xyz)

                    t_displacement = torch.ones(
                        (local_displacement.size(0), 1, local_displacement.size(2), local_displacement.size(3)),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((local_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator in ['+', 'addition']:
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    feature = self._spatial_aggregate(feature, weights)
                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv16(MultilevelConv):
    # v29 动机:
    # 继续沿用 EEQ 的“最小结构改动”路线，只允许 query 缩放做小幅残差调整，
    # 避免大幅几何形变破坏稳定性。
    # 改动原理:
    # scaling = base_scale * (1 + alpha * tanh(delta))，alpha 很小，保证有界微调。
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 scale_residual_strength: float = 0.10):
        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )
        self.scale_residual_strength = scale_residual_strength
        self.register_buffer("base_scale_1", torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.register_buffer("base_scale_2", torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.register_buffer("base_scale_3", torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.scale_delta_1 = nn.Parameter(torch.zeros(1, 1, 3))
        self.scale_delta_2 = nn.Parameter(torch.zeros(1, 1, 3))
        self.scale_delta_3 = nn.Parameter(torch.zeros(1, 1, 3))

    def _get_level_scaling(self, level: int, sampled_xyz: torch.Tensor, device: torch.device) -> torch.Tensor:
        if level == 1:
            base_scale = self.base_scale_1.to(device)
            delta = self.scale_delta_1.to(device)
        elif level == 2:
            base_scale = self.base_scale_2.to(device)
            delta = self.scale_delta_2.to(device)
        else:
            base_scale = self.base_scale_3.to(device)
            delta = self.scale_delta_3.to(device)
        bounded_delta = self.scale_residual_strength * torch.tanh(delta)
        return base_scale * (1.0 + bounded_delta)

    def _scale_displacement(self, xyz_displacement: torch.Tensor, t_displacement: torch.Tensor, device: torch.device) -> torch.Tensor:
        return torch.cat((xyz_displacement, t_displacement), dim=1)

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultilevelConv16: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultilevelConv16: Temporal length error!"

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for _ in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for _ in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)
            window_xyz = [xyzs[i] for i in temporal_window]
            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                window_xyz[t - temporal_window.start], npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = window_xyz[t - temporal_window.start].transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2, sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()
                new_xyzs_levels[level].append(sampled_xyz)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                scaling = self._get_level_scaling(level, sampled_xyz, device)

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]
                    neighbor_xyz_query = neighbor_xyz * scaling
                    sampled_xyz_query = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz_query, sampled_xyz_query)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz_query.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = self._scale_displacement(xyz_displacement, t_displacement, device)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)
                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)
                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv17(MultilevelConv16):
    # v31 动机:
    # 只对时间位移通道引入极小可学习门控，保留 v29 的稳定空间 EEQ 微调，
    # 以最低风险增强时序辨别力。
    # 改动原理:
    # dt' = dt * (1 + beta * tanh(gamma))，其中 beta 很小。
    def __init__(self, *args, temporal_residual_strength: float = 0.15, **kwargs):
        super().__init__(*args, **kwargs)
        self.temporal_residual_strength = temporal_residual_strength
        self.temporal_delta = nn.Parameter(torch.zeros(1, 1, 1, 1))

    def _scale_displacement(self, xyz_displacement: torch.Tensor, t_displacement: torch.Tensor, device: torch.device) -> torch.Tensor:
        t_scale = 1.0 + self.temporal_residual_strength * torch.tanh(self.temporal_delta.to(device))
        t_displacement = t_displacement * t_scale
        return torch.cat((xyz_displacement, t_displacement), dim=1)


class MultilevelConv18(MultilevelConv16):
    # v32 动机:
    # 在 v29 的有界微调基础上，引入基于局部几何不确定性(方差)的弱自适应，
    # 让 EEQ 在“局部更发散/更密集”时做极小幅度调节。
    # 改动原理:
    # 使用 sampled_xyz 的统计量预测 delta_scale，再通过 tanh 和小系数约束，
    # 并叠加到 level scaling 上。
    def __init__(self, *args, uncertainty_strength: float = 0.08, **kwargs):
        super().__init__(*args, **kwargs)
        self.uncertainty_strength = uncertainty_strength
        self.uncertainty_adapter = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 3),
        )
        nn.init.zeros_(self.uncertainty_adapter[-1].weight)
        nn.init.zeros_(self.uncertainty_adapter[-1].bias)

    def _get_level_scaling(self, level: int, sampled_xyz: torch.Tensor, device: torch.device) -> torch.Tensor:
        base_scaling = super()._get_level_scaling(level, sampled_xyz, device)
        stats = sampled_xyz.var(dim=1, unbiased=False)  # (B, 3)
        delta = torch.tanh(self.uncertainty_adapter(stats)).unsqueeze(1)  # (B, 1, 3)
        return base_scaling * (1.0 + self.uncertainty_strength * delta)


class MultilevelConv3(MultilevelConv2):
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 candidate_multiplier: int = 2,
                 query_hidden_dim: int = 32,
                 min_scale: float = 0.25,
                 max_scale: float = 4.0,
                 max_rotation: float = math.pi / 4.0,
                 soft_temperature: float = 0.25,
                 ego_motion_mix: float = 0.5):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz,
            candidate_multiplier=candidate_multiplier,
            query_hidden_dim=query_hidden_dim,
            min_scale=min_scale,
            max_scale=max_scale,
            max_rotation=max_rotation,
            soft_temperature=soft_temperature
        )

        self.ego_motion_mix = ego_motion_mix
        self.query_param_net = nn.Sequential(
            nn.Linear(8, query_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(query_hidden_dim, query_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(query_hidden_dim, 6)
        )

    def _build_ego_sensor_frame(self, anchor_xyz: torch.Tensor, ego_motion: torch.Tensor) -> torch.Tensor:
        device = anchor_xyz.device
        dtype = anchor_xyz.dtype

        ray_dir = F.normalize(anchor_xyz, dim=-1, eps=1e-6)
        ego_dir = F.normalize(ego_motion, dim=-1, eps=1e-6)
        mixed_dir = F.normalize(ray_dir + self.ego_motion_mix * ego_dir, dim=-1, eps=1e-6)

        world_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 1, 3)
        alt_up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype).view(1, 1, 3)

        right = torch.cross(mixed_dir, ego_dir, dim=-1)
        degenerate = torch.norm(right, dim=-1, keepdim=True) < 1e-4
        alt_right = torch.cross(world_up.expand_as(mixed_dir), mixed_dir, dim=-1)
        right = torch.where(degenerate, alt_right, right)
        second_degenerate = torch.norm(right, dim=-1, keepdim=True) < 1e-4
        fallback_right = torch.cross(alt_up.expand_as(mixed_dir), mixed_dir, dim=-1)
        right = torch.where(second_degenerate, fallback_right, right)
        right = F.normalize(right, dim=-1, eps=1e-6)

        up = torch.cross(mixed_dir, right, dim=-1)
        up = F.normalize(up, dim=-1, eps=1e-6)

        return torch.stack([right, up, mixed_dir], dim=-1)

    def _sensor_aware_query(self, sampled_xyz: torch.Tensor, neighbor_xyz: torch.Tensor, ego_motion: torch.Tensor):
        neighbor_xyz = neighbor_xyz.contiguous()
        sampled_xyz = sampled_xyz.contiguous()

        _, candidate_idx = self.knn(neighbor_xyz, sampled_xyz)
        candidate_idx = candidate_idx.int().to(sampled_xyz.device)

        neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
        grouped_xyz = point_utils.grouping_operation(neighbor_xyz_flipped, candidate_idx)
        anchor_xyz = sampled_xyz.transpose(1, 2).contiguous().unsqueeze(-1)
        raw_displacement = grouped_xyz - anchor_xyz

        candidate_distance = torch.sqrt((raw_displacement ** 2).sum(dim=1) + 1e-8)
        anchor_depth = torch.norm(sampled_xyz, dim=-1, keepdim=True)
        local_density = candidate_distance.mean(dim=-1, keepdim=True)
        ego_motion = ego_motion.expand_as(sampled_xyz)
        query_descriptor = torch.cat([sampled_xyz, anchor_depth, local_density, ego_motion], dim=-1)

        query_params = self.query_param_net(query_descriptor)
        scale_delta = torch.tanh(query_params[..., :3])
        rotation_delta = torch.tanh(query_params[..., 3:]) * self.max_rotation

        base_scale = self.scale_xyz.abs().clamp_min(1e-3).expand_as(scale_delta)
        adaptive_scale = torch.clamp(base_scale * torch.exp(scale_delta), self.min_scale, self.max_scale)

        sensor_frame = self._build_ego_sensor_frame(sampled_xyz, ego_motion)
        residual_rotation = self._axis_angle_to_matrix(rotation_delta)
        oriented_frame = torch.matmul(sensor_frame, residual_rotation)

        raw_disp_bn3k = raw_displacement.permute(0, 2, 1, 3).contiguous()
        local_disp_bn3k = torch.einsum(
            'bnij,bnjk->bnik',
            oriented_frame.transpose(-1, -2),
            raw_disp_bn3k
        )
        local_displacement = local_disp_bn3k.permute(0, 2, 1, 3).contiguous()

        weighted_displacement = local_displacement * adaptive_scale.permute(0, 2, 1).unsqueeze(-1)
        ellipsoid_dist2 = (weighted_displacement ** 2).sum(dim=1)

        topk_values, topk_idx = torch.topk(ellipsoid_dist2, k=self.k, dim=-1, largest=False)
        selected_local_disp = self._gather_grouped(local_displacement, topk_idx)
        selected_idx = torch.gather(candidate_idx.long(), dim=-1, index=topk_idx)

        valid_mask = topk_values <= (self.r ** 2)
        fallback_mask = ~valid_mask.any(dim=-1, keepdim=True)
        valid_mask = valid_mask | fallback_mask.expand_as(valid_mask)

        weights = torch.softmax(-topk_values / max(self.soft_temperature, 1e-6), dim=-1)
        weights = weights * valid_mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        return selected_idx.int(), selected_local_disp, weights

    def _estimate_ego_motion(self, center_xyz: torch.Tensor, neighbor_xyz: torch.Tensor) -> torch.Tensor:
        center_centroid = center_xyz.mean(dim=1, keepdim=True)
        neighbor_centroid = neighbor_xyz.mean(dim=1, keepdim=True)
        ego_motion = neighbor_centroid - center_centroid
        return F.normalize(ego_motion, dim=-1, eps=1e-6)

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device
        _, T, _, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConv3: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConv3: Temporal length error!"

        xyzs = self._split_and_pad_xyz(xyzs)
        if self.in_planes != 0:
            features = self._split_and_pad_features(features)

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)
            center_xyz = xyzs[t]

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            ego_motion_by_frame = {
                i: self._estimate_ego_motion(center_xyz, xyzs[i]) for i in temporal_window
            }

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]
                    ego_motion = ego_motion_by_frame[i]
                    idx, local_displacement, weights = self._sensor_aware_query(sampled_xyz, neighbor_xyz, ego_motion)

                    t_displacement = torch.ones(
                        (local_displacement.size(0), 1, local_displacement.size(2), local_displacement.size(3)),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((local_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator in ['+', 'addition']:
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    feature = self._spatial_aggregate(feature, weights)
                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv4(MultilevelConv):
    """
    Axis-aligned EEQ with depth/view-adaptive global scaling.
    Keeps ball_query and axis alignment unchanged, but replaces the fixed
    global scale_xyz by a per-window, per-sample adaptive scale that depends
    on the depth distribution of the center frame.
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 adapt_hidden_dim: int = 16,
                 min_scale: float = 0.25,
                 max_scale: float = 4.0):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.adapt_hidden_dim = adapt_hidden_dim
        self.min_scale = min_scale
        self.max_scale = max_scale

        # Take simple depth statistics of the center frame as input:
        # [mean_depth, max_depth, std_depth] -> delta_scale_xyz
        self.scale_adapter = nn.Sequential(
            nn.Linear(3, adapt_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(adapt_hidden_dim, 3)
        )

    def _split_and_pad_xyz(self, xyzs: torch.Tensor):
        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]
        return xyzs

    def _split_and_pad_features(self, features: torch.Tensor):
        features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
        features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

        if self.temporal_padding_mode == 'zeros':
            feature_padding = torch.zeros_like(features[0])
            for _ in range(self.temporal_padding[0]):
                features = [feature_padding] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [feature_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                features = [features[0]] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [features[-1]]
        return features

    def _compute_adaptive_scale(self, center_xyz: torch.Tensor) -> torch.Tensor:
        """
        center_xyz: (B, N, 3) of the temporal center frame.
        Returns:
            scaling: (B, 1, 3) axis-aligned global scaling per sample.
        """
        device = center_xyz.device
        B, N, _ = center_xyz.shape

        depths = torch.norm(center_xyz, dim=-1)  # (B, N)
        mean_depth = depths.mean(dim=-1, keepdim=True)           # (B, 1)
        max_depth = depths.max(dim=-1, keepdim=True)[0]          # (B, 1)
        std_depth = depths.std(dim=-1, keepdim=True)             # (B, 1)

        stats = torch.cat([mean_depth, max_depth, std_depth], dim=-1)  # (B, 3)
        delta = torch.tanh(self.scale_adapter(stats))                  # (B, 3)

        base_scale = self.scale_xyz.view(1, 1, 3).expand(B, 1, 3).abs().clamp_min(1e-3)
        # Keep the new scale close to base_scale: multiplicative perturbation in [0.5, 1.5] roughly.
        scale_factor = 1.0 + 0.5 * delta.unsqueeze(1)  # (B, 1, 3)
        adaptive_scale = torch.clamp(base_scale * scale_factor, self.min_scale, self.max_scale)
        return adaptive_scale.to(device)

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        """
        Same output interface as MultilevelConv, but with depth/view-adaptive
        axis-aligned scaling used inside EEQ.
        """
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConv4: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConv4: Temporal length error!"

        xyzs = self._split_and_pad_xyz(xyzs)
        if self.in_planes != 0:
            features = self._split_and_pad_features(features)

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            # Center frame for this temporal window
            center_xyz = xyzs[t]  # (B, N, 3)

            # Depth/view-adaptive global scaling for this window and batch.
            scaling = self._compute_adaptive_scale(center_xyz)   # (B, 1, 3)

            window_xyz = [xyzs[i] for i in temporal_window]
            window_features = [features[i] for i in temporal_window] if self.in_planes != 0 else None

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()  # (B, n_points_level)

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()  # (B, 3, N)
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()  # (B, n_points_level, 3)

                new_xyzs_levels[level].append(sampled_xyz)

                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)  # (B, n_points_level, 3, 1)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]  # (B, N, 3)

                    # Apply adaptive axis-aligned scaling (global per sample, axis-aligned).
                    neighbor_xyz_scaled = neighbor_xyz * scaling      # broadcast (B, N, 3)
                    sampled_xyz_scaled = sampled_xyz * scaling        # (B, n_points_level, 3)

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz_scaled, sampled_xyz_scaled)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz_scaled.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator in ['+', 'addition', '+']:
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv5(MultilevelConv):
    """
    v18 embedding: keep MultilevelConv (ball_query, axis-aligned) unchanged,
    but use level-specific (per-window, per-sample) adaptive axis-aligned scaling.

    Compared to MultilevelConv4 (v17):
      - scaling is computed from sampled_xyz of each level (anchors), not the full frame
      - adds view-direction statistics (mean abs ray components) besides depth stats
      - adapter is residual and zero-initialized (starts as identity -> closer to v14)
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 adapt_hidden_dim: int = 24,
                 min_scale: float = 0.25,
                 max_scale: float = 4.0,
                 delta_scale_strength: float = 0.35):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.min_scale = min_scale
        self.max_scale = max_scale
        self.delta_scale_strength = delta_scale_strength

        # [mean_depth, max_depth, std_depth, mean|rx|, mean|ry|, mean|rz|] -> delta_scale_xyz
        self.scale_adapter = nn.Sequential(
            nn.Linear(6, adapt_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(adapt_hidden_dim, 3)
        )
        # Zero-init the last layer so the module starts as identity scaling.
        nn.init.zeros_(self.scale_adapter[-1].weight)
        nn.init.zeros_(self.scale_adapter[-1].bias)

    def _split_and_pad_xyz(self, xyzs: torch.Tensor):
        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]
        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]
        return xyzs

    def _split_and_pad_features(self, features: torch.Tensor):
        features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
        features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]
        if self.temporal_padding_mode == 'zeros':
            feature_padding = torch.zeros_like(features[0])
            for _ in range(self.temporal_padding[0]):
                features = [feature_padding] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [feature_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                features = [features[0]] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [features[-1]]
        return features

    def _compute_level_adaptive_scale(self, sampled_xyz: torch.Tensor) -> torch.Tensor:
        """
        sampled_xyz: (B, n_points_level, 3) anchor points for a level.
        Returns:
            scaling: (B, 1, 3) axis-aligned scaling (global for this level+window).
        """
        B = sampled_xyz.size(0)
        depths = torch.norm(sampled_xyz, dim=-1)  # (B, n)
        mean_depth = depths.mean(dim=-1, keepdim=True)
        max_depth = depths.max(dim=-1, keepdim=True)[0]
        std_depth = depths.std(dim=-1, keepdim=True)

        rays = F.normalize(sampled_xyz, dim=-1, eps=1e-6)  # (B, n, 3)
        view_stats = rays.abs().mean(dim=1)                # (B, 3)

        stats = torch.cat([mean_depth, max_depth, std_depth, view_stats], dim=-1)  # (B, 6)
        delta = torch.tanh(self.scale_adapter(stats))  # (B, 3), small residual by design

        base_scale = self.scale_xyz.view(1, 1, 3).expand(B, 1, 3).abs().clamp_min(1e-3)
        scale_factor = 1.0 + self.delta_scale_strength * delta.unsqueeze(1)  # (B, 1, 3)
        adaptive_scale = torch.clamp(base_scale * scale_factor, self.min_scale, self.max_scale)
        return adaptive_scale

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConv5: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConv5: Temporal length error!"

        xyzs = self._split_and_pad_xyz(xyzs)
        if self.in_planes != 0:
            features = self._split_and_pad_features(features)

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)
            center_xyz = xyzs[t]  # (B, N, 3)

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()  # (B, n_points_level, 3)

                # Level-specific adaptive scaling computed from anchors.
                scaling = self._compute_level_adaptive_scale(sampled_xyz).to(device)  # (B, 1, 3)

                new_xyzs_levels[level].append(sampled_xyz)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)  # (B, n_points_level, 3, 1)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]  # (B, N, 3)

                    neighbor_xyz_scaled = neighbor_xyz * scaling
                    sampled_xyz_scaled = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz_scaled, sampled_xyz_scaled)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz_scaled.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator in ['+', 'addition']:
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv6(MultilevelConv):
    """
    v19 embedding: Depth/View-Adaptive Radius Query (DAR-EEQ).

    Keep the whole MultilevelConv pipeline unchanged (ball_query + grouping + MLP),
    but replace the fixed radius r by an adaptive radius r' predicted from
    level anchors' depth/view statistics.

    This is a smaller code change than adaptive scaling (no coordinate transform),
    keeps speed close to v14, and the adapter is residual + zero-initialized so
    the model starts identical to v14 (r' = r).
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 adapt_hidden_dim: int = 24,
                 min_radius_ratio: float = 0.5,
                 max_radius_ratio: float = 1.5,
                 delta_radius_strength: float = 0.25):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.min_radius_ratio = min_radius_ratio
        self.max_radius_ratio = max_radius_ratio
        self.delta_radius_strength = delta_radius_strength

        # Same stats as v18: depth + view direction
        # [mean_depth, max_depth, std_depth, mean|rx|, mean|ry|, mean|rz|] -> delta_radius (scalar)
        self.radius_adapter = nn.Sequential(
            nn.Linear(6, adapt_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(adapt_hidden_dim, 1)
        )
        nn.init.zeros_(self.radius_adapter[-1].weight)
        nn.init.zeros_(self.radius_adapter[-1].bias)

    def _split_and_pad_xyz(self, xyzs: torch.Tensor):
        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]
        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]
        return xyzs

    def _split_and_pad_features(self, features: torch.Tensor):
        features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
        features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]
        if self.temporal_padding_mode == 'zeros':
            feature_padding = torch.zeros_like(features[0])
            for _ in range(self.temporal_padding[0]):
                features = [feature_padding] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [feature_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                features = [features[0]] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [features[-1]]
        return features

    def _compute_level_adaptive_radius(self, sampled_xyz: torch.Tensor) -> torch.Tensor:
        """
        sampled_xyz: (B, n_points_level, 3)
        Returns:
            radius: (B,) adaptive radius per sample for this level+window
        """
        depths = torch.norm(sampled_xyz, dim=-1)  # (B, n)
        mean_depth = depths.mean(dim=-1, keepdim=True)
        max_depth = depths.max(dim=-1, keepdim=True)[0]
        std_depth = depths.std(dim=-1, keepdim=True)

        rays = F.normalize(sampled_xyz, dim=-1, eps=1e-6)
        view_stats = rays.abs().mean(dim=1)  # (B, 3)

        stats = torch.cat([mean_depth, max_depth, std_depth, view_stats], dim=-1)  # (B, 6)
        delta = torch.tanh(self.radius_adapter(stats)).squeeze(-1)                 # (B,)

        ratio = 1.0 + self.delta_radius_strength * delta
        ratio = torch.clamp(ratio, self.min_radius_ratio, self.max_radius_ratio)
        return self.r * ratio

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConv6: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConv6: Temporal length error!"

        xyzs = self._split_and_pad_xyz(xyzs)
        if self.in_planes != 0:
            features = self._split_and_pad_features(features)

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)
            center_xyz = xyzs[t]

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                # Adaptive radius per sample (B,)
                radius_adapt = self._compute_level_adaptive_radius(sampled_xyz).to(device)

                new_xyzs_levels[level].append(sampled_xyz)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    # ball_query expects a float radius; to keep it fast and simple,
                    # we use the batch mean radius here (very small behavior change).
                    # If you want per-sample radius strictly, we can implement a
                    # masked over-query variant, but that's a larger change.
                    r_eff = float(radius_adapt.mean().item())

                    idx = point_utils.ball_query(r_eff, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator in ['+', 'addition']:
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConvViewPrior(MultilevelConv):
    """
    Geometry-preserving EEQ enhancement with a lightweight view-prior encoder.

    The original EEQ query pipeline is preserved:
        scale -> ball_query -> grouping -> displacement conv

    We only optionally modulate:
      A) the displacement feature after conv_d (FiLM style)
      B) the EEQ scale_xyz with a small residual predicted from the view prior

    All modulation heads are zero-initialized so the initial behavior matches
    the original MultilevelConv as closely as possible.
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 view_hidden_dim: int = 16,
                 scale_delta_strength: float = 0.05,
                 use_displacement_mod: bool = False,
                 use_scale_mod: bool = False):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.use_displacement_mod = use_displacement_mod
        self.use_scale_mod = use_scale_mod
        self.scale_delta_strength = scale_delta_strength

        self.view_prior_encoder = nn.Sequential(
            nn.Linear(6, view_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(view_hidden_dim, view_hidden_dim),
            nn.ReLU(inplace=True)
        )

        if self.use_displacement_mod:
            self.disp_gamma = nn.Linear(view_hidden_dim, mlp_planes[0])
            self.disp_beta = nn.Linear(view_hidden_dim, mlp_planes[0])
            nn.init.zeros_(self.disp_gamma.weight)
            nn.init.zeros_(self.disp_gamma.bias)
            nn.init.zeros_(self.disp_beta.weight)
            nn.init.zeros_(self.disp_beta.bias)

        if self.use_scale_mod:
            self.scale_delta = nn.Linear(view_hidden_dim, 3)
            nn.init.zeros_(self.scale_delta.weight)
            nn.init.zeros_(self.scale_delta.bias)

    def _split_and_pad_xyz(self, xyzs: torch.Tensor):
        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]
        return xyzs

    def _split_and_pad_features(self, features: torch.Tensor):
        features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
        features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

        if self.temporal_padding_mode == 'zeros':
            feature_padding = torch.zeros_like(features[0])
            for _ in range(self.temporal_padding[0]):
                features = [feature_padding] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [feature_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                features = [features[0]] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [features[-1]]
        return features

    def _encode_view_prior(self, center_xyz: torch.Tensor) -> torch.Tensor:
        depths = torch.norm(center_xyz, dim=-1)  # (B, N)
        mean_depth = depths.mean(dim=-1, keepdim=True)
        max_depth = depths.max(dim=-1, keepdim=True)[0]
        std_depth = depths.std(dim=-1, keepdim=True)

        rays = F.normalize(center_xyz, dim=-1, eps=1e-6)
        view_stats = rays.abs().mean(dim=1)  # (B, 3)

        stats = torch.cat([mean_depth, max_depth, std_depth, view_stats], dim=-1)  # (B, 6)
        return self.view_prior_encoder(stats)

    def _compute_scaling(self, view_prior: torch.Tensor, device: torch.device) -> torch.Tensor:
        base_scale = self.scale_xyz.to(device)
        if not self.use_scale_mod:
            return base_scale

        delta = torch.tanh(self.scale_delta(view_prior)).unsqueeze(1)  # (B, 1, 3)
        return base_scale.expand(view_prior.size(0), -1, -1) * (1.0 + self.scale_delta_strength * delta)

    def _modulate_displacement(self, displacement: torch.Tensor, view_prior: torch.Tensor) -> torch.Tensor:
        if not self.use_displacement_mod:
            return displacement

        gamma = self.disp_gamma(view_prior).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.disp_beta(view_prior).unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        return displacement * (1.0 + gamma) + beta

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device

        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConvVP: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConvVP: Temporal length error!"

        xyzs = self._split_and_pad_xyz(xyzs)

        if self.in_planes != 0:
            features = self._split_and_pad_features(features)

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}

        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            center_xyz = xyzs[t]
            view_prior = self._encode_view_prior(center_xyz)
            scaling = self._compute_scaling(view_prior, device)

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)

                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz_query = neighbor_xyz * scaling
                    sampled_xyz_query = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz_query, sampled_xyz_query)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz_query.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)
                    displacement = self._modulate_displacement(displacement, view_prior)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator in ['+', 'addition']:
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv7(MultilevelConvViewPrior):
    """v20: scheme A, modulate displacement only."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, use_displacement_mod=True, use_scale_mod=False, **kwargs)


class MultilevelConv8(MultilevelConvViewPrior):
    """v21: scheme A+B, modulate displacement and scale."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, use_displacement_mod=True, use_scale_mod=True, **kwargs)


class MultilevelConv9(MultilevelConvViewPrior):
    """v22: scheme B, modulate scale only."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, use_displacement_mod=False, use_scale_mod=True, **kwargs)


class MultilevelConvViewPriorResidual(MultilevelConv):
    """
    More conservative view-prior modulation for EEQ displacement.

    Key design choices for stability:
      - level-specific prior computed from sampled_xyz of each level
      - multiplicative-only residual gate (no additive beta)
      - zero-initialized residual strength so the model starts exactly at baseline
      - default modulation only on the coarse level (level_3)
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 view_hidden_dim: int = 16,
                 enabled_levels: List[int] = [3],
                 scalar_gate: bool = False):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.scalar_gate = scalar_gate
        self.enabled_levels = set(enabled_levels)

        self.view_prior_encoder = nn.Sequential(
            nn.Linear(6, view_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(view_hidden_dim, view_hidden_dim),
            nn.ReLU(inplace=True)
        )

        gate_out_dim = 1 if scalar_gate else mlp_planes[0]
        self.level_gate_heads = nn.ModuleList([
            nn.Linear(view_hidden_dim, gate_out_dim) for _ in range(3)
        ])
        for gate_head in self.level_gate_heads:
            nn.init.zeros_(gate_head.weight)
            nn.init.zeros_(gate_head.bias)

        # One residual strength per level, initialized to zero.
        self.level_res_scale = nn.Parameter(torch.zeros(3, dtype=torch.float32))

    def _split_and_pad_xyz(self, xyzs: torch.Tensor):
        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]
        return xyzs

    def _split_and_pad_features(self, features: torch.Tensor):
        features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
        features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

        if self.temporal_padding_mode == 'zeros':
            feature_padding = torch.zeros_like(features[0])
            for _ in range(self.temporal_padding[0]):
                features = [feature_padding] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [feature_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                features = [features[0]] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [features[-1]]
        return features

    def _encode_level_view_prior(self, sampled_xyz: torch.Tensor) -> torch.Tensor:
        depths = torch.norm(sampled_xyz, dim=-1)
        mean_depth = depths.mean(dim=-1, keepdim=True)
        max_depth = depths.max(dim=-1, keepdim=True)[0]
        std_depth = depths.std(dim=-1, keepdim=True)

        rays = F.normalize(sampled_xyz, dim=-1, eps=1e-6)
        view_stats = rays.abs().mean(dim=1)

        stats = torch.cat([mean_depth, max_depth, std_depth, view_stats], dim=-1)
        return self.view_prior_encoder(stats)

    def _apply_level_gate(self, displacement: torch.Tensor, view_prior: torch.Tensor, level: int) -> torch.Tensor:
        if level not in self.enabled_levels:
            return displacement

        gate = torch.tanh(self.level_gate_heads[level - 1](view_prior))
        if self.scalar_gate:
            gate = gate.unsqueeze(-1).unsqueeze(-1)
        else:
            gate = gate.unsqueeze(-1).unsqueeze(-1)

        alpha = self.level_res_scale[level - 1]
        return displacement + alpha * gate * displacement

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device

        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConvVPR: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConvVPR: Temporal length error!"

        xyzs = self._split_and_pad_xyz(xyzs)

        if self.in_planes != 0:
            features = self._split_and_pad_features(features)

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)
            center_xyz = xyzs[t]
            scaling = self.scale_xyz.to(device)

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                view_prior = self._encode_level_view_prior(sampled_xyz)
                new_xyzs_levels[level].append(sampled_xyz)

                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]
                    neighbor_xyz_query = neighbor_xyz * scaling
                    sampled_xyz_query = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz_query, sampled_xyz_query)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz_query.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)
                    displacement = self._apply_level_gate(displacement, view_prior, level)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator in ['+', 'addition']:
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv10(MultilevelConvViewPriorResidual):
    """v23: level-specific channel-wise residual gate, default only on level_3."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, enabled_levels=[3], scalar_gate=False, **kwargs)


class MultilevelConv11(MultilevelConvViewPriorResidual):
    """v24: level-specific scalar residual gate, default only on level_3."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, enabled_levels=[3], scalar_gate=True, **kwargs)


class MultilevelConv12(MultilevelConv):
    """
    v25: Coarse-aware Hierarchical Residual EEQ (C-HR-EEQ).

    Preserve the original EEQ query mechanism and only apply a tiny residual
    calibration to the coarse-level (level_3) scale_xyz. This keeps levels 1/2
    identical to the baseline EEQ while allowing the dominant coarse branch to
    adapt its anisotropic metric slightly based on stable depth-view statistics.
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 coarse_hidden_dim: int = 16):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.coarse_prior_encoder = nn.Sequential(
            nn.Linear(5, coarse_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(coarse_hidden_dim, 3)
        )
        nn.init.zeros_(self.coarse_prior_encoder[-1].weight)
        nn.init.zeros_(self.coarse_prior_encoder[-1].bias)

        # Zero-init so training starts exactly from the original EEQ scale.
        self.coarse_res_scale = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def _split_and_pad_xyz(self, xyzs: torch.Tensor):
        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]
        return xyzs

    def _split_and_pad_features(self, features: torch.Tensor):
        features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
        features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

        if self.temporal_padding_mode == 'zeros':
            feature_padding = torch.zeros_like(features[0])
            for _ in range(self.temporal_padding[0]):
                features = [feature_padding] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [feature_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                features = [features[0]] + features
            for _ in range(self.temporal_padding[1]):
                features = features + [features[-1]]
        return features

    def _compute_coarse_scaling(self, sampled_xyz: torch.Tensor, device: torch.device) -> torch.Tensor:
        depths = torch.norm(sampled_xyz, dim=-1)
        mean_depth = depths.mean(dim=-1, keepdim=True)
        std_depth = depths.std(dim=-1, keepdim=True)

        rays = F.normalize(sampled_xyz, dim=-1, eps=1e-6)
        view_stats = rays.abs().mean(dim=1)  # (B, 3)

        stats = torch.cat([mean_depth, std_depth, view_stats], dim=-1)  # (B, 5)
        delta = torch.tanh(self.coarse_prior_encoder(stats)).unsqueeze(1)  # (B, 1, 3)

        base_scale = self.scale_xyz.to(device).expand(sampled_xyz.size(0), -1, -1)
        return base_scale * (1.0 + self.coarse_res_scale * delta)

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device

        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultiP4DConv12: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultiP4DConv12: Temporal length error!"

        xyzs = self._split_and_pad_xyz(xyzs)

        if self.in_planes != 0:
            features = self._split_and_pad_features(features)

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)
            center_xyz = xyzs[t]

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz,
                    2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                # Only the coarse level receives residual EEQ scale calibration.
                if level == 3:
                    scaling = self._compute_coarse_scaling(sampled_xyz, device)
                else:
                    scaling = self.scale_xyz.to(device)

                new_xyzs_levels[level].append(sampled_xyz)

                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz_query = neighbor_xyz * scaling
                    sampled_xyz_query = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz_query, sampled_xyz_query)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz_query.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32,
                        device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator in ['+', 'addition']:
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv13(MultilevelConv):
    """
    v26: Per-level EEQ Scale.

    Each of the three hierarchy levels owns an independent learnable scale_xyz,
    allowing the anisotropic ellipsoid shape to adapt differently at fine,
    medium, and coarse spatial resolutions.  The base self.scale_xyz is reused
    for level 1; two additional nn.Parameters are added for levels 2 & 3.
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0]):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.scale_xyz_2 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.scale_xyz_3 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultilevelConv13: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultilevelConv13: Temporal length error!"

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for i in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for i in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for i in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for i in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for i in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for i in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for i in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for i in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        level_scales = {
            1: self.scale_xyz,
            2: self.scale_xyz_2,
            3: self.scale_xyz_3,
        }

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            window_xyz = [xyzs[i] for i in temporal_window]
            window_features = [features[i] for i in temporal_window] if self.in_planes != 0 else None

            sampled_indices = point_utils.multilevel_neighborhood_sampling(window_xyz[t - temporal_window.start], npoints_hierarchy, k=16, radius=self.r)

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = window_xyz[t - temporal_window.start].transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)

                anchor_xyz_flipped = sampled_xyz.transpose(1, 2).contiguous()
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)

                level_features = []

                scaling = level_scales[level].to(device)

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size()[0], 1, xyz_displacement.size()[2], xyz_displacement.size()[3]),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv14(MultilevelConv):
    """
    v27: Per-level EEQ Scale + Learnable Spatio-Temporal Displacement Scale.

    Combines two minimal geometric priors:
      1) Per-level EEQ scale (same as MultilevelConv13): independent learnable
         scale_xyz for each hierarchy level.
      2) Learnable displacement scale: a 4-element parameter [sx, sy, sz, st]
         that re-weights the xyz and temporal displacement channels before
         conv_d, allowing the network to learn the relative importance of
         spatial vs. temporal displacement.
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0]):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.scale_xyz_2 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.scale_xyz_3 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.disp_scale = nn.Parameter(torch.ones(1, 4, 1, 1))

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultilevelConv14: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultilevelConv14: Temporal length error!"

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for i in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for i in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for i in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for i in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for i in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for i in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for i in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for i in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        level_scales = {
            1: self.scale_xyz,
            2: self.scale_xyz_2,
            3: self.scale_xyz_3,
        }

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            window_xyz = [xyzs[i] for i in temporal_window]
            window_features = [features[i] for i in temporal_window] if self.in_planes != 0 else None

            sampled_indices = point_utils.multilevel_neighborhood_sampling(window_xyz[t - temporal_window.start], npoints_hierarchy, k=16, radius=self.r)

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = window_xyz[t - temporal_window.start].transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)

                anchor_xyz_flipped = sampled_xyz.transpose(1, 2).contiguous()
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)

                level_features = []

                scaling = level_scales[level].to(device)

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size()[0], 1, xyz_displacement.size()[2], xyz_displacement.size()[3]),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = displacement * self.disp_scale
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv15(MultilevelConv):
    """
    v28: Learnable Spatio-Temporal Displacement Scale.

    Adds a single 4-element learnable parameter [sx, sy, sz, st] that
    re-weights the raw displacement vector (dx, dy, dz, dt) before it enters
    conv_d.  This lets the network learn the relative importance of spatial
    vs. temporal displacement without touching the EEQ query mechanism.
    """

    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0]):

        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )

        self.disp_scale = nn.Parameter(torch.ones(1, 4, 1, 1))

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1), "MultilevelConv15: Temporal kernel size should be odd!"
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0), "MultilevelConv15: Temporal length error!"

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for i in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for i in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for i in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for i in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]

            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for i in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for i in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for i in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for i in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            window_xyz = [xyzs[i] for i in temporal_window]
            window_features = [features[i] for i in temporal_window] if self.in_planes != 0 else None

            sampled_indices = point_utils.multilevel_neighborhood_sampling(window_xyz[t - temporal_window.start], npoints_hierarchy, k=16, radius=self.r)

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = window_xyz[t - temporal_window.start].transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2,
                    sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)

                anchor_xyz_flipped = sampled_xyz.transpose(1, 2).contiguous()
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)

                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    scaling = self.scale_xyz.to(device)
                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size()[0], 1, xyz_displacement.size()[2], xyz_displacement.size()[3]),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = displacement * self.disp_scale
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)

                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)

                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features

class MultilevelConv19(MultilevelConv):
    """v33: Distance-Adaptive EEQ with Linear(2,3) view-prior encoder (9 new params).

    Replaces the fixed EEQ scale_xyz with a per-sample adaptive scale that
    depends on depth statistics of the center frame:
        scale' = scale_xyz * (1 + delta_strength * tanh(Linear([mean_d, std_d])))

    Zero-initialized so initial behavior matches original EEQ exactly.
    """
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 delta_strength: float = 0.10):
        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )
        self.delta_strength = delta_strength
        self.view_adapter = nn.Linear(2, 3, bias=True)
        nn.init.zeros_(self.view_adapter.weight)
        nn.init.zeros_(self.view_adapter.bias)

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1)
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0)

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]
            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for _ in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for _ in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            center_xyz = xyzs[t]
            depth = torch.norm(center_xyz, dim=-1)
            view_stats = torch.cat([
                depth.mean(dim=-1, keepdim=True),
                depth.std(dim=-1, keepdim=True),
            ], dim=-1)
            delta = self.delta_strength * torch.tanh(self.view_adapter(view_stats))
            scaling = self.scale_xyz.to(device) * (1.0 + delta).unsqueeze(1)

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2, sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)
                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv20(MultilevelConv):
    """v34: Ultra-minimal Distance-Adaptive EEQ (3 new params).

    Uses a single depth scalar (log-compressed mean depth of center frame) and
    3 learnable per-axis slopes to produce a bounded scale residual:
        scale' = scale_xyz * (1 + delta_strength * tanh(depth_slope * normed_depth))

    Zero-initialized slopes so initial behavior matches original EEQ exactly.
    The log compression maps 3-50m to ~[0.46, 1.31], stabilizing gradients.
    """
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 delta_strength: float = 0.05):
        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )
        self.delta_strength = delta_strength
        self.depth_scale = nn.Parameter(torch.zeros(3))

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1)
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0)

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]
            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for _ in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for _ in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            center_xyz = xyzs[t]
            mean_depth = torch.norm(center_xyz, dim=-1).mean(dim=-1)
            normed_depth = torch.log1p(mean_depth) / 3.0
            delta = self.delta_strength * torch.tanh(self.depth_scale * normed_depth.unsqueeze(-1))
            scaling = self.scale_xyz.to(device) * (1.0 + delta).unsqueeze(1)

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2, sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)
                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv21(MultilevelConv):
    """v35: Per-level Distance-Adaptive EEQ (v26 + v34).

    Combines v26's per-level independent scale_xyz with v34's depth-adaptive
    residual mechanism. Each hierarchy level owns:
      - its own base scale_xyz (learnable, like v26)
      - its own depth_scale slopes (zero-init, like v34)

    Per-level scaling formula:
        scale'_l = scale_xyz_l * (1 + delta_strength * tanh(depth_scale_l * normed_depth))

    New params: 3 levels x (3 base + 3 slope) = 18 total (9 base + 9 slope).
    """
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 delta_strength: float = 0.05):
        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )
        self.delta_strength = delta_strength

        self.scale_xyz_2 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.scale_xyz_3 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))

        self.depth_scale_1 = nn.Parameter(torch.zeros(3))
        self.depth_scale_2 = nn.Parameter(torch.zeros(3))
        self.depth_scale_3 = nn.Parameter(torch.zeros(3))

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1)
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0)

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]
            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for _ in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for _ in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        level_base_scales = {
            1: self.scale_xyz,
            2: self.scale_xyz_2,
            3: self.scale_xyz_3,
        }
        level_depth_scales = {
            1: self.depth_scale_1,
            2: self.depth_scale_2,
            3: self.depth_scale_3,
        }

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            center_xyz = xyzs[t]
            mean_depth = torch.norm(center_xyz, dim=-1).mean(dim=-1)
            normed_depth = torch.log1p(mean_depth) / 3.0

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2, sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                base_scale = level_base_scales[level].to(device)
                ds = level_depth_scales[level]
                delta = self.delta_strength * torch.tanh(ds * normed_depth.unsqueeze(-1))
                scaling = base_scale * (1.0 + delta).unsqueeze(1)

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)
                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv22(MultilevelConv):
    """v36: Per-level Distance-Adaptive EEQ with level-specific depth signal.

    Compared to v35 (MultilevelConv21):
      - Depth is computed from sampled_xyz of each level (not from center_xyz),
        so level 1 (96 dense pts) sees local/near depth and level 3 (24 sparse
        pts) sees global/far depth — each level gets a physically meaningful
        depth signal matching its spatial resolution.
      - delta_strength raised to 0.10 for more adaptation room.

    Per-level scaling formula:
        d_l  = log1p(mean||sampled_xyz_l||) / 3
        scale'_l = scale_xyz_l * (1 + delta_strength * tanh(depth_scale_l * d_l))

    New params: 3 levels x (3 base + 3 slope) = 18 total.
    """
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 delta_strength: float = 0.10):
        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )
        self.delta_strength = delta_strength

        self.scale_xyz_2 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.scale_xyz_3 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))

        self.depth_scale_1 = nn.Parameter(torch.zeros(3))
        self.depth_scale_2 = nn.Parameter(torch.zeros(3))
        self.depth_scale_3 = nn.Parameter(torch.zeros(3))

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1)
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0)

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]
            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for _ in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for _ in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        level_base_scales = {
            1: self.scale_xyz,
            2: self.scale_xyz_2,
            3: self.scale_xyz_3,
        }
        level_depth_scales = {
            1: self.depth_scale_1,
            2: self.depth_scale_2,
            3: self.depth_scale_3,
        }

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            center_xyz = xyzs[t]

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2, sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                level_depth = torch.norm(sampled_xyz, dim=-1).mean(dim=-1)
                normed_depth = torch.log1p(level_depth) / 3.0

                base_scale = level_base_scales[level].to(device)
                ds = level_depth_scales[level]
                delta = self.delta_strength * torch.tanh(ds * normed_depth.unsqueeze(-1))
                scaling = base_scale * (1.0 + delta).unsqueeze(1)

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)
                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv23(MultilevelConv):
    """v37: Centered Linear Distance-Adaptive EEQ (3 new params).

    Fixes v34's formula by:
      1) Centering the depth signal so typical depth -> delta=0 (identical to v14).
         Near -> negative delta, far -> positive delta (or vice versa).
      2) Replacing tanh with linear + clamp: simpler, better gradient, and
         the full dynamic range is used for depth adaptation rather than
         being wasted on a near-constant offset.

    Formula:
        d_c = log1p(mean_depth) / 3.0 - depth_center
        delta = clamp(depth_scale * d_c, -alpha, +alpha)
        scale' = scale_xyz * (1 + delta)

    At typical observation distance (d_c ≈ 0): scale' = scale_xyz exactly.
    New params: 3 (same as v34).
    """
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 delta_strength: float = 0.05,
                 depth_center: float = 0.8):
        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )
        self.delta_strength = delta_strength
        self.depth_center = depth_center
        self.depth_scale = nn.Parameter(torch.zeros(3))

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1)
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0)

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]
            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for _ in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for _ in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            center_xyz = xyzs[t]
            mean_depth = torch.norm(center_xyz, dim=-1).mean(dim=-1)
            d_centered = torch.log1p(mean_depth) / 3.0 - self.depth_center
            delta = (self.depth_scale * d_centered.unsqueeze(-1)).clamp(-self.delta_strength, self.delta_strength)
            scaling = self.scale_xyz.to(device) * (1.0 + delta).unsqueeze(1)

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2, sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)
                anchor_xyz_expanded = sampled_xyz.unsqueeze(3)
                level_features = []

                for i in temporal_window:
                    neighbor_xyz = xyzs[i]

                    neighbor_xyz = neighbor_xyz * scaling
                    sampled_xyz = sampled_xyz * scaling

                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, sampled_xyz)
                    idx = idx.int().to(device)

                    neighbor_xyz_flipped = neighbor_xyz.transpose(1, 2).contiguous()
                    neighbor_xyz_grouped = point_utils.grouping_operation(neighbor_xyz_flipped, idx)

                    xyz_displacement = neighbor_xyz_grouped - anchor_xyz_expanded.transpose(1, 2).contiguous()
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)
                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features


class MultilevelConv24(MultilevelConv):
    """v38: Per-level Centered Linear DA-EEQ (v26 per-level scale + v37 centered depth).

    Combines v26's per-level independent base scales with v37's centered linear
    depth adaptation. Each hierarchy level owns:
      - its own base scale_xyz (learnable, like v26)
      - its own depth_scale slopes (zero-init, like v37)

    Per-level formula:
        d_c = log1p(mean_depth) / 3.0 - depth_center
        delta_l = clamp(depth_scale_l * d_c, -alpha, +alpha)
        scale'_l = base_scale_l * (1 + delta_l)

    At typical depth (d_c=0): scale'_l = base_scale_l (pure v26 behavior).
    Near/far: symmetric adaptation around each level's learned static shape.

    New params: 3 levels x (3 base + 3 slope) = 18 total.
    """
    def __init__(self,
                 in_planes: int,
                 mlp_planes: List[int],
                 mlp_batch_norm: List[bool],
                 mlp_activation: List[bool],
                 spatial_kernel_size: [float, int],
                 spatial_stride: int,
                 temporal_kernel_size: int,
                 temporal_stride: int = 1,
                 temporal_padding: [int, int] = [0, 0],
                 temporal_padding_mode: str = 'replicate',
                 operator: str = 'addition',
                 spatial_pooling: str = 'max',
                 temporal_pooling: str = 'sum',
                 bias: bool = False,
                 scale_xyz: List[float] = [1.0, 1.0, 1.0],
                 delta_strength: float = 0.30,
                 depth_center: float = 0.8):
        super().__init__(
            in_planes=in_planes,
            mlp_planes=mlp_planes,
            mlp_batch_norm=mlp_batch_norm,
            mlp_activation=mlp_activation,
            spatial_kernel_size=spatial_kernel_size,
            spatial_stride=spatial_stride,
            temporal_kernel_size=temporal_kernel_size,
            temporal_stride=temporal_stride,
            temporal_padding=temporal_padding,
            temporal_padding_mode=temporal_padding_mode,
            operator=operator,
            spatial_pooling=spatial_pooling,
            temporal_pooling=temporal_pooling,
            bias=bias,
            scale_xyz=scale_xyz
        )
        self.delta_strength = delta_strength
        self.depth_center = depth_center

        self.scale_xyz_2 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))
        self.scale_xyz_3 = nn.Parameter(torch.tensor(scale_xyz, dtype=torch.float32).view(1, 1, 3))

        self.depth_scale_1 = nn.Parameter(torch.zeros(3))
        self.depth_scale_2 = nn.Parameter(torch.zeros(3))
        self.depth_scale_3 = nn.Parameter(torch.zeros(3))

    def forward(self, xyzs: torch.Tensor, features: torch.Tensor = None):
        device = xyzs.device
        B, T, N, _ = xyzs.shape

        assert (self.temporal_kernel_size % 2 == 1)
        assert ((T + sum(self.temporal_padding) - self.temporal_kernel_size) % self.temporal_stride == 0)

        xyzs = torch.split(tensor=xyzs, split_size_or_sections=1, dim=1)
        xyzs = [torch.squeeze(input=xyz, dim=1).contiguous() for xyz in xyzs]

        if self.temporal_padding_mode == 'zeros':
            xyz_padding = torch.zeros_like(xyzs[0])
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyz_padding] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyz_padding]
        else:
            for _ in range(self.temporal_padding[0]):
                xyzs = [xyzs[0]] + xyzs
            for _ in range(self.temporal_padding[1]):
                xyzs = xyzs + [xyzs[-1]]

        if self.in_planes != 0:
            features = torch.split(tensor=features, split_size_or_sections=1, dim=1)
            features = [torch.squeeze(input=feature, dim=1).contiguous() for feature in features]
            if self.temporal_padding_mode == 'zeros':
                feature_padding = torch.zeros_like(features[0])
                for _ in range(self.temporal_padding[0]):
                    features = [feature_padding] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [feature_padding]
            else:
                for _ in range(self.temporal_padding[0]):
                    features = [features[0]] + features
                for _ in range(self.temporal_padding[1]):
                    features = features + [features[-1]]

        new_xyzs_levels = {1: [], 2: [], 3: []}
        new_features_levels = {1: [], 2: [], 3: []}
        npoints_hierarchy = [96, 48, 24]

        level_base_scales = {
            1: self.scale_xyz,
            2: self.scale_xyz_2,
            3: self.scale_xyz_3,
        }
        level_depth_scales = {
            1: self.depth_scale_1,
            2: self.depth_scale_2,
            3: self.depth_scale_3,
        }

        for t in range(self.temporal_kernel_size // 2, len(xyzs) - self.temporal_kernel_size // 2, self.temporal_stride):
            temporal_window = range(t - self.temporal_kernel_size // 2, t + self.temporal_kernel_size // 2 + 1)

            center_xyz = xyzs[t]
            mean_depth = torch.norm(center_xyz, dim=-1).mean(dim=-1)
            d_centered = torch.log1p(mean_depth) / 3.0 - self.depth_center

            sampled_indices = point_utils.multilevel_neighborhood_sampling(
                center_xyz, npoints_hierarchy, k=16, radius=self.r
            )

            for level in [1, 2, 3]:
                level_key = f"level_{level}"
                sampled_inds = sampled_indices[level_key].to(device).long()

                gathered_xyz = center_xyz.transpose(1, 2).contiguous()
                sampled_xyz = torch.gather(
                    gathered_xyz, 2, sampled_inds.unsqueeze(1).expand(-1, 3, -1)
                ).transpose(1, 2).contiguous()

                new_xyzs_levels[level].append(sampled_xyz)
                level_features = []

                mode = getattr(self, 'geometry_mode', 'full')
                if mode == 'fixed':
                    scaling = torch.ones_like(sampled_xyz[:, :1])
                else:
                    parameter_level = 1 if mode == 'dp_only' else level
                    base_scale = level_base_scales[parameter_level]
                    slope = level_depth_scales[parameter_level]
                    delta = (slope * d_centered.unsqueeze(-1)).clamp(
                        -self.delta_strength, self.delta_strength
                    ) if mode != 'ls_only' else torch.zeros_like(d_centered.unsqueeze(-1) * slope)
                    scaling = base_scale * (1.0 + delta).unsqueeze(1)
                scaled_anchor = (sampled_xyz * scaling).contiguous()

                for i in temporal_window:
                    neighbor_xyz = (xyzs[i] * scaling).contiguous()
                    idx = point_utils.ball_query(self.r, self.k, neighbor_xyz, scaled_anchor)
                    idx = idx.int().to(device)
                    grouped = point_utils.grouping_operation(
                        neighbor_xyz.transpose(1, 2).contiguous(), idx
                    )
                    xyz_displacement = grouped - scaled_anchor.transpose(1, 2).unsqueeze(-1)
                    if getattr(self, 'capture_neighbors', False):
                        self.neighbor_telemetry.append((
                            t, level, i, idx.detach(), xyz_displacement.detach()
                        ))
                    t_displacement = torch.ones(
                        (xyz_displacement.size(0), 1, xyz_displacement.size(2), xyz_displacement.size(3)),
                        dtype=torch.float32, device=device
                    ) * (i - t)
                    displacement = torch.cat((xyz_displacement, t_displacement), dim=1)
                    displacement = self.conv_d(displacement)

                    if self.in_planes != 0:
                        neighbor_feature_grouped = point_utils.grouping_operation(features[i], idx)
                        feature = self.conv_f(neighbor_feature_grouped)
                        if self.operator == '+':
                            feature = feature + displacement
                        else:
                            feature = feature * displacement
                    else:
                        feature = displacement

                    feature = self.mlp(feature)
                    if self.spatial_pooling == 'max':
                        feature = torch.max(feature, dim=-1)[0]
                    elif self.spatial_pooling == 'sum':
                        feature = torch.sum(feature, dim=-1)
                    else:
                        feature = torch.mean(feature, dim=-1)

                    level_features.append(feature)

                level_features = torch.stack(level_features, dim=1)
                if self.temporal_pooling == 'max':
                    level_features = torch.max(level_features, dim=1)[0]
                elif self.temporal_pooling == 'sum':
                    level_features = torch.sum(level_features, dim=1)
                else:
                    level_features = torch.mean(level_features, dim=1)

                new_features_levels[level].append(level_features)

        final_new_xyzs = {}
        final_new_features = {}
        for level in [1, 2, 3]:
            final_new_xyzs[level] = torch.stack(new_xyzs_levels[level], dim=1)
            final_new_features[level] = torch.stack(new_features_levels[level], dim=1)

        return final_new_xyzs, final_new_features
