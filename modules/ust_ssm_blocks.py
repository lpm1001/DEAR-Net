# UST-SSM style blocks for ACTIVE-MoE: STSAL + Mamba (AggregationSSM).
# Use UST's bimamba_ssm (bidirectional Mamba) when available, else mamba_ssm.

import os
import sys
import torch
import torch.nn as nn
from knn_cuda import KNN
from timm.models.layers import DropPath

# Prefer bimamba_ssm from UST-SSM-clean (same Mamba as UST)
_here = os.path.dirname(os.path.abspath(__file__))
_activeroot = os.path.dirname(_here)
_ust_modules = os.path.join(_activeroot, '..', 'UST-SSM-clean', 'modules')
if os.path.isdir(_ust_modules) and _ust_modules not in sys.path:
    sys.path.insert(0, _ust_modules)
try:
    from bimamba_ssm.modules.mamba_simple import Mamba  # UST bidirectional Mamba
except (ImportError, TypeError, AttributeError):
    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except ImportError:
        Mamba = None


class GroupFeature(nn.Module):
    """KNN grouping: for each point, get k neighbors. From UST-SSM."""
    def __init__(self, group_size):
        super().__init__()
        self.group_size = group_size
        self.knn = KNN(k=self.group_size, transpose_mode=True)

    def forward(self, xyz, feat):
        batch_size, num_points, _ = xyz.shape
        C = feat.shape[-1]
        _, idx = self.knn(xyz, xyz)
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = (idx + idx_base).view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(batch_size, num_points, self.group_size, 3).contiguous()
        neighborhood_feat = feat.contiguous().view(-1, C)[idx, :]
        neighborhood_feat = neighborhood_feat.view(
            batch_size, num_points, self.group_size, C).contiguous()
        neighborhood = neighborhood - xyz.unsqueeze(2)
        return neighborhood, neighborhood_feat


class K_Norm(nn.Module):
    """K-neighbor normalization + affine. From UST-SSM."""
    def __init__(self, out_dim, k_group_size, alpha=100, beta=1000):
        super().__init__()
        self.group_feat = GroupFeature(k_group_size)
        self.affine_alpha_feat = nn.Parameter(torch.ones([1, 1, 1, out_dim]))
        self.affine_beta_feat = nn.Parameter(torch.zeros([1, 1, 1, out_dim]))

    def forward(self, lc_xyz, lc_x):
        knn_xyz, knn_x = self.group_feat(lc_xyz, lc_x)
        mean_x = lc_x.unsqueeze(dim=-2)
        std_x = torch.std(knn_x - mean_x) + 1e-5
        mean_xyz = lc_xyz.unsqueeze(dim=-2)
        std_xyz = torch.std(knn_xyz - mean_xyz) + 1e-5
        knn_x = (knn_x - mean_x) / std_x
        knn_xyz = (knn_xyz - mean_xyz) / std_xyz
        B, G, K, C = knn_x.shape
        knn_x = torch.cat([knn_x, lc_x.reshape(B, G, 1, -1).repeat(1, 1, K, 1)], dim=-1)
        knn_x = self.affine_alpha_feat * knn_x + self.affine_beta_feat
        knn_x_w = knn_x.permute(0, 3, 1, 2)
        return knn_x_w


class K_Pool(nn.Module):
    """Softmax-style aggregation over K. From UST-SSM."""
    def __init__(self):
        super().__init__()

    def forward(self, knn_x_w):
        e_x = torch.exp(knn_x_w)
        up = (knn_x_w * e_x).mean(-1)
        down = e_x.mean(-1) + 1e-8
        return up / down


class Post_ShareMLP(nn.Module):
    """1x1 conv + optional permute. From UST-SSM."""
    def __init__(self, in_dim, out_dim, permute=True):
        super().__init__()
        self.share_mlp = nn.Conv1d(in_dim, out_dim, 1)
        self.permute = permute

    def forward(self, x):
        if self.permute:
            return self.share_mlp(x).permute(0, 2, 1)
        return self.share_mlp(x)


class STSAL(nn.Module):
    """Spatial-Temporal Spatial Aggregation Layer. From UST-SSM."""
    def __init__(self, lga_out_dim, k_group_size, alpha=100, beta=1000,
                 mlp_in_dim=None, mlp_out_dim=None, num_group=128,
                 act_layer=nn.SiLU, drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        mlp_in_dim = mlp_in_dim or lga_out_dim
        mlp_out_dim = mlp_out_dim or lga_out_dim // 2
        self.lga = K_Norm(lga_out_dim, k_group_size, alpha, beta)
        self.kpool = K_Pool()
        self.mlp = Post_ShareMLP(mlp_in_dim, mlp_out_dim)
        self.pre_norm_ft = norm_layer(lga_out_dim)
        self.act = act_layer()

    def forward(self, center, feat):
        B, G, C = feat.shape
        lc_x_w = self.lga(center, feat)
        lc_x_w = self.kpool(lc_x_w)
        lc_x_w = self.pre_norm_ft(lc_x_w.permute(0, 2, 1))
        lc_x = self.mlp(lc_x_w.permute(0, 2, 1))
        return self.act(lc_x)


class AggregationSSM(nn.Module):
    """UST-SSM block: STSAL (spatial) + Mamba (temporal). Same as UST-SSM."""
    def __init__(self, dim, k_group_size=8, alpha=100, beta=1000, num_group=128,
                 drop_path=0., act_layer=nn.SiLU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.stsal = STSAL(
            lga_out_dim=dim * 2,
            k_group_size=k_group_size,
            alpha=alpha,
            beta=beta,
            mlp_in_dim=dim * 2,
            mlp_out_dim=dim,
            num_group=num_group,
            act_layer=act_layer,
            drop_path=drop_path,
            norm_layer=norm_layer,
        )
        if Mamba is None:
            raise ImportError("mamba_ssm is required for AggregationSSM. Install with: pip install mamba_ssm")
        self.mixer = Mamba(d_model=dim)

    def forward(self, center, x):
        # center: (B, N, 3), x: (B, N, C)
        x = x + self.drop_path(self.stsal(center, self.norm1(x)))
        x = x + self.drop_path(self.mixer(self.norm2(x)))
        return x
