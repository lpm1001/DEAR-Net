import math
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
import sys 
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)
_MODULES = os.path.join(ROOT_DIR, 'modules')
sys.path.append(_MODULES)
# Prefer UST's bimamba_ssm (bidirectional Mamba) for Mamba branch
_UST_SSM_MODULES = os.path.join(ROOT_DIR, '..', 'UST-SSM-clean', 'modules')
if os.path.isdir(_UST_SSM_MODULES) and _UST_SSM_MODULES not in sys.path:
    sys.path.insert(0, _UST_SSM_MODULES)
try:
    from bimamba_ssm.modules.mamba_simple import Mamba  # UST bidirectional Mamba
except Exception:
    try:
        from mamba_ssm.modules.mamba_simple import Mamba  # fallback: unidirectional
    except Exception:
        Mamba = None  # Mamba-only ablations are unavailable in lightweight eval/visualization envs.
from multilevel_convolution import *
from transformer_v1 import *
from ust_ssm_blocks import AggregationSSM


class GranularityGate(nn.Module):
    """Gating network for Mixture-of-Experts fusion of multi-granularity branches.
    
    Takes the pooled feature vectors from all expert branches as input,
    and produces per-sample softmax weights to adaptively combine them.
    Includes optional noise for exploration during training (Switch Transformer style).
    
    Args:
        dim: feature dimension of each expert output
        num_experts: number of expert branches (default 3 for three granularity levels)
    """
    def __init__(self, dim, num_experts=3):
        super().__init__()
        self.num_experts = num_experts
        self.gate = nn.Sequential(
            nn.LayerNorm(dim * num_experts),
            nn.Linear(dim * num_experts, dim),
            nn.GELU(),
            nn.Linear(dim, num_experts),
        )
        # Learnable noise scale for training exploration
        self.noise_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, expert_features):
        """
        Args:
            expert_features: list of [B, dim] tensors, one per expert
        Returns:
            weights: [B, num_experts] softmax gating weights
            raw_logits: [B, num_experts] pre-softmax logits (for load balancing loss)
        """
        # Concatenate all expert features as gate input
        gate_input = torch.cat(expert_features, dim=-1)       # [B, num_experts * dim]
        logits = self.gate(gate_input)                         # [B, num_experts]
        
        # Add noise during training for exploration
        if self.training:
            noise = torch.randn_like(logits) * F.softplus(self.noise_scale)
            logits = logits + noise
        
        weights = F.softmax(logits, dim=-1)                    # [B, num_experts]
        return weights, logits


class ACTIVEPC(nn.Module):
    def __init__(self, radius, nsamples, spatial_stride,                                
                 temporal_kernel_size, temporal_stride,                               
                 dim, depth, heads, dim_head, dropout1,                            
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):                                    
        super().__init__()

        self.tube_embedding1 = MultilevelConv(in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
                                  spatial_kernel_size=[radius, nsamples], spatial_stride=2,
                                  temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
                                  operator='+', spatial_pooling='max', temporal_pooling='max')

        # MaskedTransformer with routing-based attention mask (different num_tokens per granularity)
        # Level 1 (finest, 96 pts): more tokens -> finer-grained clustering
        # Level 2 (medium, 48 pts): medium tokens
        # Level 3 (coarsest, 24 pts): fewer tokens -> coarser clustering
        self.transformer1 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_1, dropout=dropout1)
        self.transformer2 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_2, dropout=dropout1)
        self.transformer3 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_3, dropout=dropout1)
        self.gmp1 = nn.AdaptiveMaxPool1d(1)

        self.gap2 = nn.AdaptiveAvgPool1d(1)

        self.gap3 = nn.AdaptiveAvgPool1d(1)

        self.mlp_head1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
            nn.Linear(mlp_dim, num_classes),
        )

        self.mlp_head2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
            nn.Linear(mlp_dim, num_classes),
        )

        self.mlp_head3 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
            nn.Linear(mlp_dim, num_classes),
        )




    def forward(self, input):                    
        device = input.get_device()
        
        xyzs, features = self.tube_embedding1(input)           
        
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]
        self._last_level_xyzs = [xyzs1.detach(), xyzs2.detach(), xyzs3.detach()]

        features1 = features1.permute(0, 1, 3, 2)   
        output1 = self.transformer1(xyzs1, features1)
        B,L,N,C = output1.shape
        output1 = output1.reshape(B, L * N,  C)
        output1 = output1.permute(0, 2, 1)

        output1 = self.gmp1(output1).squeeze(-1)
        output1 = self.mlp_head1(output1)  

        features2 = features2.permute(0, 1, 3, 2)   
        output2 = self.transformer2(xyzs2, features2)

        B,L,N,C = output2.shape
        output2 = output2.reshape(B, L * N,  C)
        output2 = output2.permute(0, 2, 1)
        output2 = self.gap2(output2).squeeze(-1) 
        output2 = self.mlp_head2(output2) 


        fusion_output = (output1 + output2) / 2

        B, L, n, _ = xyzs3.shape
        C = features3.shape[2]
        features3 = features3.permute(0, 1, 3, 2)  

        output = self.transformer3(xyzs3, features3)    

        B,L,N,C = output.shape
        output = output.reshape(B, L * N,  C)
        output = output.permute(0, 2, 1)
        output = self.gap3(output).squeeze(-1)
        output = self.mlp_head3(output)

        logits3 = output
        output = (fusion_output + logits3)/2
        self._last_branch_logits = torch.stack([output1, output2, logits3], dim=1).detach()
        self._last_fused_logits = output.detach()

        return output


class ACTIVEPC_MoE(nn.Module):
    """ACTIVEPC with Mixture-of-Experts fusion.
    
    Replaces the fixed averaging of multi-granularity branches with a learned
    gating network that produces sample-adaptive weights. Different action types
    and motion patterns benefit from different granularity levels -- the gate
    learns to route each sample to the most suitable combination of experts.
    
    Architecture:
        MultilevelConv → 3 Expert Branches (MaskedTransformer + Pool) 
                       → GranularityGate → Weighted Feature Fusion 
                       → Shared MLP Head → output
    
    The model also returns a load balancing loss to encourage the gate to use
    all experts rather than collapsing to a single one.
    """
    def __init__(self, radius, nsamples, spatial_stride,                                
                 temporal_kernel_size, temporal_stride,                               
                 dim, depth, heads, dim_head, dropout1,                            
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):                                    
        super().__init__()

        self.dim = dim
        self.num_experts = 3

        self.tube_embedding1 = MultilevelConv(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max')

        # Three expert branches with granularity-adaptive attention masks
        self.transformer1 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_1, dropout=dropout1)
        self.transformer2 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_2, dropout=dropout1)
        self.transformer3 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_3, dropout=dropout1)

        # Pooling: each expert produces [B, dim]
        self.pool1 = nn.AdaptiveMaxPool1d(1)
        self.pool2 = nn.AdaptiveAvgPool1d(1)
        self.pool3 = nn.AdaptiveAvgPool1d(1)

        # MoE gating network
        self.gate = GranularityGate(dim, num_experts=self.num_experts)

        # Shared classification head (replaces 3 separate mlp_heads)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
            nn.Linear(mlp_dim, num_classes),
        )

    def load_balance_loss(self, gate_logits):
        """Compute load balancing loss to encourage uniform expert utilization.
        
        Following Switch Transformer (Fedus et al., 2021), this loss penalizes
        imbalanced routing by encouraging each expert to receive similar amounts
        of probability mass across the batch.
        
        Args:
            gate_logits: [B, num_experts] raw gate logits (pre-softmax)
        Returns:
            loss: scalar load balancing loss
        """
        # fraction of samples where each expert is the top choice
        top1 = torch.argmax(gate_logits, dim=-1)                                    # [B]
        freq = torch.zeros(self.num_experts, device=gate_logits.device)
        for i in range(self.num_experts):
            freq[i] = (top1 == i).float().mean()
        
        # average gating probability per expert
        prob = F.softmax(gate_logits, dim=-1).mean(dim=0)                            # [num_experts]
        
        # loss = num_experts * sum(freq_i * prob_i), minimized when uniform
        lb_loss = self.num_experts * (freq * prob).sum()
        return lb_loss

    def forward(self, input):                    
        device = input.get_device()
        
        xyzs, features = self.tube_embedding1(input)           
        
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        # Expert 1: finest granularity (96 pts)
        features1 = features1.permute(0, 1, 3, 2)   
        out1 = self.transformer1(xyzs1, features1)
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        feat1 = self.pool1(out1).squeeze(-1)                                         # [B, dim]

        # Expert 2: medium granularity (48 pts)
        features2 = features2.permute(0, 1, 3, 2)   
        out2 = self.transformer2(xyzs2, features2)
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        feat2 = self.pool2(out2).squeeze(-1)                                         # [B, dim]

        # Expert 3: coarsest granularity (24 pts)
        features3 = features3.permute(0, 1, 3, 2)  
        out3 = self.transformer3(xyzs3, features3)    
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        feat3 = self.pool3(out3).squeeze(-1)                                         # [B, dim]

        # MoE gating: sample-adaptive fusion weights
        gate_weights, gate_logits = self.gate([feat1, feat2, feat3])                 # [B, 3], [B, 3]

        # Weighted feature fusion in feature space
        expert_feats = torch.stack([feat1, feat2, feat3], dim=1)                     # [B, 3, dim]
        gate_weights_expanded = gate_weights.unsqueeze(-1)                           # [B, 3, 1]
        fused_feat = (expert_feats * gate_weights_expanded).sum(dim=1)               # [B, dim]

        # Shared classification head
        output = self.mlp_head(fused_feat)                                           # [B, num_classes]

        # Compute load balancing loss
        lb_loss = self.load_balance_loss(gate_logits)

        return output, lb_loss


class ACTIVEPC_MoE_v3(nn.Module):
    """ACTIVEPC with adaptive logit-space MoE fusion.
    
    Keeps three independent classification heads (preserving the ensemble/voting
    benefit of the original ACTIVEPC), but replaces the fixed averaging weights
    [0.25, 0.25, 0.5] with a lightweight gating network that produces per-sample
    adaptive weights. This combines ensemble advantage with input-adaptive routing.
    
    Key differences from ACTIVEPC_MoE (v1/v2):
        - Fusion happens in LOGIT space (after mlp_heads), not feature space
        - Three independent mlp_heads are preserved (ensemble effect)
        - Gate is ultra-lightweight (single linear layer) to avoid overfitting
    
    Architecture:
        MultilevelConv → 3 Expert Branches (MaskedTransformer + Pool + mlp_head)
                       → each produces logits [B, num_classes]
                       → Lightweight Gate (from pooled features) → w1, w2, w3
                       → output = w1*logits1 + w2*logits2 + w3*logits3
    """
    def __init__(self, radius, nsamples, spatial_stride,                                
                 temporal_kernel_size, temporal_stride,                               
                 dim, depth, heads, dim_head, dropout1,                            
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):                                    
        super().__init__()

        self.dim = dim
        self.num_experts = 3

        self.tube_embedding1 = MultilevelConv(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max')

        # Three expert branches with granularity-adaptive attention masks
        self.transformer1 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_1, dropout=dropout1)
        self.transformer2 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_2, dropout=dropout1)
        self.transformer3 = MaskedTransformer(dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_3, dropout=dropout1)

        # Pooling
        self.pool1 = nn.AdaptiveMaxPool1d(1)
        self.pool2 = nn.AdaptiveAvgPool1d(1)
        self.pool3 = nn.AdaptiveAvgPool1d(1)

        # Three independent classification heads (ensemble effect)
        self.mlp_head1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
            nn.Linear(mlp_dim, num_classes),
        )
        self.mlp_head2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
            nn.Linear(mlp_dim, num_classes),
        )
        self.mlp_head3 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
            nn.Linear(mlp_dim, num_classes),
        )

        # Ultra-lightweight gate: single linear from concatenated pooled features
        # Deliberately minimal to avoid overfitting and ensure stable training
        self.gate = nn.Sequential(
            nn.Linear(dim * 3, self.num_experts),
        )

    def load_balance_loss(self, gate_logits):
        """Compute load balancing loss to encourage balanced expert utilization."""
        top1 = torch.argmax(gate_logits, dim=-1)
        freq = torch.zeros(self.num_experts, device=gate_logits.device)
        for i in range(self.num_experts):
            freq[i] = (top1 == i).float().mean()
        prob = F.softmax(gate_logits, dim=-1).mean(dim=0)
        lb_loss = self.num_experts * (freq * prob).sum()
        return lb_loss

    def forward(self, input):                    
        device = input.get_device()
        
        xyzs, features = self.tube_embedding1(input)           
        
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        # Expert 1: finest granularity (96 pts)
        features1 = features1.permute(0, 1, 3, 2)   
        out1 = self.transformer1(xyzs1, features1)
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        feat1 = self.pool1(out1).squeeze(-1)                    # [B, dim]
        logits1 = self.mlp_head1(feat1)                          # [B, num_classes]

        # Expert 2: medium granularity (48 pts)
        features2 = features2.permute(0, 1, 3, 2)   
        out2 = self.transformer2(xyzs2, features2)
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        feat2 = self.pool2(out2).squeeze(-1)                    # [B, dim]
        logits2 = self.mlp_head2(feat2)                          # [B, num_classes]

        # Expert 3: coarsest granularity (24 pts)
        features3 = features3.permute(0, 1, 3, 2)  
        out3 = self.transformer3(xyzs3, features3)    
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        feat3 = self.pool3(out3).squeeze(-1)                    # [B, dim]
        logits3 = self.mlp_head3(feat3)                          # [B, num_classes]

        # Lightweight gate: produce adaptive weights from pooled features
        gate_input = torch.cat([feat1.detach(), feat2.detach(), feat3.detach()], dim=-1)  # [B, 3*dim]
        gate_logits = self.gate(gate_input)                      # [B, 3]
        gate_weights = F.softmax(gate_logits, dim=-1)            # [B, 3]

        # Adaptive logit-space fusion (preserves ensemble effect)
        w1 = gate_weights[:, 0].unsqueeze(-1)                   # [B, 1]
        w2 = gate_weights[:, 1].unsqueeze(-1)                   # [B, 1]
        w3 = gate_weights[:, 2].unsqueeze(-1)                   # [B, 1]
        output = w1 * logits1 + w2 * logits2 + w3 * logits3     # [B, num_classes]

        lb_loss = self.load_balance_loss(gate_logits)

        return output, lb_loss


class ACTIVEPC_MoE_v4(ACTIVEPC):
    """ACTIVEPC with true Mixture-of-Experts fusion.
    
    Three granularity branches are three experts. A gating network observes
    the RAW input point cloud sequence (motion patterns, spatial distribution)
    and produces per-sample softmax weights to route each sample to the most
    suitable combination of experts -- standard MoE paradigm: route BEFORE
    expert computation, not after.
    
    Gate is initialized so that softmax(output) = [0.25, 0.25, 0.5], making
    the model equivalent to ACTIVEPC at epoch 0. The gate then freely learns
    to route different inputs to different experts based on motion patterns.
    """
    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.num_experts = 3

        # Gate takes raw input: (B, T, N, 3) → pool over T and N → (B, 3)
        # Then a small MLP maps the global motion descriptor to expert weights
        gate_input_dim = 3  # xyz coordinates
        self.gate = nn.Sequential(
            nn.Linear(gate_input_dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, self.num_experts),
        )

        # Initialize last layer to reproduce base prior [0.25, 0.25, 0.5]:
        #   softmax([0, 0, ln2]) = [1, 1, 2]/4 = [0.25, 0.25, 0.5]
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([0.0, 0.0, math.log(2.0)]))

    def forward(self, input):
        # input: (B, T, N, 3) raw point cloud sequence

        # === Gate: route based on raw input characteristics ===
        # Global average pool over time and points → (B, 3)
        gate_input = input.mean(dim=(1, 2))                      # [B, 3]
        gate_weights = F.softmax(self.gate(gate_input), dim=-1)   # [B, num_experts]
        self._last_gate_weights = gate_weights.detach()

        # === Experts: three granularity branches (inherited from ACTIVEPC) ===
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        features1 = features1.permute(0, 1, 3, 2)
        out1 = self.transformer1(xyzs1, features1)
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        feat1 = self.gmp1(out1).squeeze(-1)
        logits1 = self.mlp_head1(feat1)

        features2 = features2.permute(0, 1, 3, 2)
        out2 = self.transformer2(xyzs2, features2)
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        feat2 = self.gap2(out2).squeeze(-1)
        logits2 = self.mlp_head2(feat2)

        features3 = features3.permute(0, 1, 3, 2)
        out3 = self.transformer3(xyzs3, features3)
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        feat3 = self.gap3(out3).squeeze(-1)
        logits3 = self.mlp_head3(feat3)

        # === MoE fusion: gate-driven logit-space combination ===
        output = (gate_weights[:, 0:1] * logits1 +
                  gate_weights[:, 1:2] * logits2 +
                  gate_weights[:, 2:3] * logits3)

        return output


class ACTIVEPC_MoE_v5(ACTIVEPC):
    """MoE with gate on pre-transformer embedding features.
    
    Gate input: features from tube_embedding BEFORE transformer processing.
    These are shared spatial-temporal embeddings at each granularity level.
    
    Rationale: Closest to standard MoE — gate routes based on input-level
    representations (what the spatial-temporal neighborhood looks like at each
    granularity) BEFORE experts process them. Gate gradients flow into the
    shared tube_embedding (no detach needed since these are not expert-specific).
    """
    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.num_experts = 3
        self.gate = nn.Sequential(
            nn.Linear(dim * self.num_experts, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, self.num_experts),
        )
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([0.0, 0.0, math.log(2.0)]))

    def forward(self, input):
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        features1 = features1.permute(0, 1, 3, 2)  # (B, L, N1, C)
        features2 = features2.permute(0, 1, 3, 2)  # (B, L, N2, C)
        features3 = features3.permute(0, 1, 3, 2)  # (B, L, N3, C)

        # Gate: route based on pre-transformer embeddings (shared, not expert-specific)
        emb1 = features1.mean(dim=(1, 2))   # (B, C)
        emb2 = features2.mean(dim=(1, 2))   # (B, C)
        emb3 = features3.mean(dim=(1, 2))   # (B, C)
        gate_input = torch.cat([emb1, emb2, emb3], dim=-1)       # (B, 3*dim)
        gate_weights = F.softmax(self.gate(gate_input), dim=-1)   # (B, 3)
        self._last_gate_weights = gate_weights.detach()

        # Expert 1
        out1 = self.transformer1(xyzs1, features1)
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        logits1 = self.mlp_head1(self.gmp1(out1).squeeze(-1))

        # Expert 2
        out2 = self.transformer2(xyzs2, features2)
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        logits2 = self.mlp_head2(self.gap2(out2).squeeze(-1))

        # Expert 3
        out3 = self.transformer3(xyzs3, features3)
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        logits3 = self.mlp_head3(self.gap3(out3).squeeze(-1))

        output = (gate_weights[:, 0:1] * logits1 +
                  gate_weights[:, 1:2] * logits2 +
                  gate_weights[:, 2:3] * logits3)
        return output


class ACTIVEPC_MoE_v6(ACTIVEPC):
    """MoE with gate on post-transformer pooled features.
    
    Gate input: feat1/2/3 — expert outputs after transformer + global pooling.
    These are high-level semantic summaries from each expert branch.
    
    Rationale: Richest features available. Gate sees what each expert has
    extracted and decides which expert's view is most useful for this sample.
    Detached to prevent gate gradients from interfering with expert training.
    """
    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.num_experts = 3
        self.gate = nn.Sequential(
            nn.Linear(dim * self.num_experts, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, self.num_experts),
        )
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([0.0, 0.0, math.log(2.0)]))

    def forward(self, input):
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        features1 = features1.permute(0, 1, 3, 2)
        out1 = self.transformer1(xyzs1, features1)
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        feat1 = self.gmp1(out1).squeeze(-1)
        logits1 = self.mlp_head1(feat1)

        features2 = features2.permute(0, 1, 3, 2)
        out2 = self.transformer2(xyzs2, features2)
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        feat2 = self.gap2(out2).squeeze(-1)
        logits2 = self.mlp_head2(feat2)

        features3 = features3.permute(0, 1, 3, 2)
        out3 = self.transformer3(xyzs3, features3)
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        feat3 = self.gap3(out3).squeeze(-1)
        logits3 = self.mlp_head3(feat3)

        # Gate: route based on post-transformer pooled features (detached)
        gate_input = torch.cat([feat1.detach(), feat2.detach(), feat3.detach()], dim=-1)
        gate_weights = F.softmax(self.gate(gate_input), dim=-1)
        self._last_gate_weights = gate_weights.detach()

        output = (gate_weights[:, 0:1] * logits1 +
                  gate_weights[:, 1:2] * logits2 +
                  gate_weights[:, 2:3] * logits3)
        return output


class ACTIVEPC_MoE_v7(ACTIVEPC):
    """MoE with gate on class prediction logits — learned ensemble.
    
    Gate input: logits1/2/3 — each expert's raw class predictions.
    Gate directly observes prediction confidence to decide weighting.
    
    Rationale: The most compressed but most direct signal. Gate learns
    "which expert is more confident/correct for this sample" — essentially
    a learned adaptive ensemble that weights experts by prediction quality.
    Detached to prevent gate from distorting expert predictions.
    """
    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.num_experts = 3
        self.gate = nn.Sequential(
            nn.Linear(num_classes * self.num_experts, 64),
            nn.GELU(),
            nn.Linear(64, self.num_experts),
        )
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([0.0, 0.0, math.log(2.0)]))

    def forward(self, input):
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        features1 = features1.permute(0, 1, 3, 2)
        out1 = self.transformer1(xyzs1, features1)
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        logits1 = self.mlp_head1(self.gmp1(out1).squeeze(-1))

        features2 = features2.permute(0, 1, 3, 2)
        out2 = self.transformer2(xyzs2, features2)
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        logits2 = self.mlp_head2(self.gap2(out2).squeeze(-1))

        features3 = features3.permute(0, 1, 3, 2)
        out3 = self.transformer3(xyzs3, features3)
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        logits3 = self.mlp_head3(self.gap3(out3).squeeze(-1))

        # Gate: route based on class predictions (detached)
        gate_input = torch.cat([logits1.detach(), logits2.detach(), logits3.detach()], dim=-1)
        gate_weights = F.softmax(self.gate(gate_input), dim=-1)
        self._last_gate_weights = gate_weights.detach()

        output = (gate_weights[:, 0:1] * logits1 +
                  gate_weights[:, 1:2] * logits2 +
                  gate_weights[:, 2:3] * logits3)
        return output


class ACTIVEPC_MoE_v8(ACTIVEPC):
    """ACTIVEPC with Cross-Expert Attention Fusion.
    
    Inspired by PoseMoE's "decouple then aggregate" philosophy.
    Instead of fusing expert outputs with scalar weights (which is just
    a 3-number linear combination), this version enables rich, dimension-wise
    information exchange between experts via cross-attention BEFORE classification.
    
    Architecture:
        Expert branches → feat1, feat2, feat3 (B, dim) each
        → Stack as 3-token sequence (B, 3, dim)
        → + Expert position embeddings (distinguish granularity levels)
        → Cross-Expert Self-Attention (each expert attends to all others)
        → FFN (non-linear feature transformation)
        → Split back to 3 enriched features
        → Independent mlp_heads → logits
        → Fixed averaging [0.25, 0.25, 0.5] (same as mask version)
    
    The key improvement: each expert's feature is ENRICHED with complementary
    information from other granularities before classification. This is
    fundamentally different from weighting logits — the features themselves
    are modified through learned cross-granularity information exchange.
    """
    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.num_experts = 3

        # Expert-type embeddings: let attention distinguish fine/medium/coarse
        self.expert_pos_embed = nn.Parameter(torch.randn(1, self.num_experts, dim) * 0.02)

        # Cross-expert self-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=8, dropout=0.1, batch_first=True)
        self.cross_norm1 = nn.LayerNorm(dim)

        # Feed-forward after attention
        self.cross_ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, dim),
            nn.Dropout(0.1),
        )
        self.cross_norm2 = nn.LayerNorm(dim)

    def forward(self, input):
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        # Expert 1: fine granularity (96 pts)
        features1 = features1.permute(0, 1, 3, 2)
        out1 = self.transformer1(xyzs1, features1)
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        feat1 = self.gmp1(out1).squeeze(-1)

        # Expert 2: medium granularity (48 pts)
        features2 = features2.permute(0, 1, 3, 2)
        out2 = self.transformer2(xyzs2, features2)
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        feat2 = self.gap2(out2).squeeze(-1)

        # Expert 3: coarse granularity (24 pts)
        features3 = features3.permute(0, 1, 3, 2)
        out3 = self.transformer3(xyzs3, features3)
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        feat3 = self.gap3(out3).squeeze(-1)

        # === Cross-Expert Attention Fusion ===
        # Stack as 3-token sequence + expert position embeddings
        expert_feats = torch.stack([feat1, feat2, feat3], dim=1)  # (B, 3, dim)
        expert_feats = expert_feats + self.expert_pos_embed

        # Self-attention: each expert attends to all experts
        attn_out, attn_weights = self.cross_attn(
            expert_feats, expert_feats, expert_feats)             # (B, 3, dim), (B, 3, 3)
        expert_feats = self.cross_norm1(expert_feats + attn_out)
        expert_feats = self.cross_norm2(expert_feats + self.cross_ffn(expert_feats))

        # Record cross-attention pattern for monitoring
        self._last_cross_attn = attn_weights.detach()             # (B, 3, 3)

        # Enriched features → independent classification heads
        logits1 = self.mlp_head1(expert_feats[:, 0])
        logits2 = self.mlp_head2(expert_feats[:, 1])
        logits3 = self.mlp_head3(expert_feats[:, 2])

        # Fixed logit fusion (same as mask version)
        output = 0.25 * logits1 + 0.25 * logits2 + 0.5 * logits3

        return output


class ACTIVEPC_MoE_v13(ACTIVEPC):
    """Mask-routed residual MoE on top of ACTIVEPC.

    This version keeps ACTIVEPC's stable fixed fusion prior [0.25, 0.25, 0.5]
    as an anchor, then learns sample-adaptive residual routing:
        y = y_base + sum_i w_i * (y_i - y_base)

    The gate also predicts per-expert mask strengths to modulate each
    MaskedTransformer's routing mask during attention computation.
    """
    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4,
                 enable_mask_routing: bool = True,
                 enable_residual_routing: bool = True,
                 enable_lb_loss: bool = False):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.num_experts = 3
        self.delta_max = 0.20

        # Ablation switches
        self.enable_mask_routing = enable_mask_routing
        self.enable_residual_routing = enable_residual_routing
        self.enable_lb_loss = enable_lb_loss

        self.gate_stem = nn.Sequential(
            nn.LayerNorm(dim * self.num_experts),
            nn.Linear(dim * self.num_experts, dim // 2),
            nn.GELU(),
        )
        self.mask_head = nn.Linear(dim // 2, self.num_experts)
        self.delta_head = nn.Linear(dim // 2, self.num_experts)

        # Start from baseline behavior: route_scale=1, delta=0
        nn.init.zeros_(self.mask_head.weight)
        nn.init.zeros_(self.mask_head.bias)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        self.register_buffer("base_prior", torch.tensor([0.25, 0.25, 0.5], dtype=torch.float32))

    def load_balance_loss(self, gate_weights: torch.Tensor) -> torch.Tensor:
        """Encourage balanced expert utilization.

        Args:
            gate_weights: [B, num_experts] softmax gating weights.
        Returns:
            Scalar load balancing loss (higher when routing is imbalanced).
        """
        with torch.no_grad():
            top1 = torch.argmax(gate_weights, dim=-1)                     # [B]
            freq = torch.zeros(self.num_experts, device=gate_weights.device)
            for i in range(self.num_experts):
                freq[i] = (top1 == i).float().mean()

        prob = gate_weights.mean(dim=0)                                   # [num_experts]
        lb_loss = self.num_experts * (freq * prob).sum()
        return lb_loss

    def forward(self, input):
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        features1 = features1.permute(0, 1, 3, 2)  # (B, L, N1, C)
        features2 = features2.permute(0, 1, 3, 2)  # (B, L, N2, C)
        features3 = features3.permute(0, 1, 3, 2)  # (B, L, N3, C)

        # Gate input from shared pre-transformer embeddings.
        emb1 = features1.mean(dim=(1, 2))
        emb2 = features2.mean(dim=(1, 2))
        emb3 = features3.mean(dim=(1, 2))
        gate_feat = self.gate_stem(torch.cat([emb1, emb2, emb3], dim=-1))

        # Per-sample mask strength in [0, 2]; 1.0 recovers default mask strength.
        if self.enable_mask_routing:
            route_scales = 2.0 * torch.sigmoid(self.mask_head(gate_feat))
        else:
            route_scales = torch.ones(
                gate_feat.size(0), self.num_experts, device=gate_feat.device, dtype=gate_feat.dtype
            )

        # Residual routing around fixed prior. Centered deltas preserve sum-to-one.
        if self.enable_residual_routing:
            delta = self.delta_max * torch.tanh(self.delta_head(gate_feat))
            delta = delta - delta.mean(dim=-1, keepdim=True)

            base_w = self.base_prior.unsqueeze(0).to(delta.dtype).expand_as(delta)
            gate_weights = base_w + delta
            gate_weights = torch.clamp(gate_weights, min=1e-4)
            gate_weights = gate_weights / gate_weights.sum(dim=-1, keepdim=True)
        else:
            gate_weights = self.base_prior.unsqueeze(0).to(gate_feat.dtype).expand(gate_feat.size(0), -1)

        self._last_gate_weights = gate_weights.detach()
        self._last_route_scale = route_scales.detach()

        out1 = self.transformer1(
            xyzs1, features1, route_scale=route_scales[:, 0] if self.enable_mask_routing else None
        )
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        logits1 = self.mlp_head1(self.gmp1(out1).squeeze(-1))

        out2 = self.transformer2(
            xyzs2, features2, route_scale=route_scales[:, 1] if self.enable_mask_routing else None
        )
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        logits2 = self.mlp_head2(self.gap2(out2).squeeze(-1))

        out3 = self.transformer3(
            xyzs3, features3, route_scale=route_scales[:, 2] if self.enable_mask_routing else None
        )
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        logits3 = self.mlp_head3(self.gap3(out3).squeeze(-1))

        base_output = 0.25 * logits1 + 0.25 * logits2 + 0.5 * logits3
        expert_logits = torch.stack([logits1, logits2, logits3], dim=1)
        output = base_output + (
            gate_weights.unsqueeze(-1) * (expert_logits - base_output.unsqueeze(1))
        ).sum(dim=1)
        if self.enable_lb_loss:
            lb_loss = self.load_balance_loss(gate_weights)
            return output, lb_loss
        return output


class ACTIVEPC_MoE_v13_nogate(ACTIVEPC):
    """ACTIVEPC with dynamic mask strength, no post-logit gating/fusion.

    This variant is designed to remove the known negative effect of gate-based
    post-logit/feature fusion. It keeps only mask-side adaptation and always
    uses ACTIVEPC's fixed fusion prior:
        output = 0.25 * logits1 + 0.25 * logits2 + 0.5 * logits3

    No gate weights are used for logit fusion.
    """

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.num_experts = 3

        # Sample-aware mask routing (only affects mask strength, not logit fusion).
        self.mask_gate = nn.Sequential(
            nn.LayerNorm(dim * self.num_experts),
            nn.Linear(dim * self.num_experts, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, self.num_experts),
        )

    def forward(self, input):
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]

        features1 = features1.permute(0, 1, 3, 2)
        features2 = features2.permute(0, 1, 3, 2)
        features3 = features3.permute(0, 1, 3, 2)

        B = features1.size(0)

        # Sample-dependent mask strength per expert in [0, 2]; 1.0 ≈ original mask behavior.
        emb1 = features1.mean(dim=(1, 2))   # [B, C]
        emb2 = features2.mean(dim=(1, 2))   # [B, C]
        emb3 = features3.mean(dim=(1, 2))   # [B, C]
        gate_input = torch.cat([emb1, emb2, emb3], dim=-1)                   # [B, 3*C]
        mask_logits = self.mask_gate(gate_input)                             # [B, 3]
        route_scales = 2.0 * torch.sigmoid(mask_logits)                      # [B, 3]

        # Expert 1
        out1 = self.transformer1(xyzs1, features1, route_scale=route_scales[:, 0])
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        logits1 = self.mlp_head1(self.gmp1(out1).squeeze(-1))

        # Expert 2
        out2 = self.transformer2(xyzs2, features2, route_scale=route_scales[:, 1])
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        logits2 = self.mlp_head2(self.gap2(out2).squeeze(-1))

        # Expert 3
        out3 = self.transformer3(xyzs3, features3, route_scale=route_scales[:, 2])
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        logits3 = self.mlp_head3(self.gap3(out3).squeeze(-1))

        # Remove post-logit residual/gated fusion and keep the stable baseline prior.
        output = 0.25 * logits1 + 0.25 * logits2 + 0.5 * logits3
        self._last_route_scale = route_scales.detach()

        return output




class ACTIVEPC_MoE_v14_nogate_special_loss(ACTIVEPC):
    """ACTIVEPC with sample-dependent mask routing and expert specialization loss, no post-logit gating.

    Compared to v13_nogate:
        - Uses the same sample-dependent mask routing (route_scales) to modulate
          the automatic attention masks of three granularity branches.
        - Adds an expert specialization loss on route_scales to encourage
          different experts to focus on different subsets of samples while
          remaining roughly balanced overall.
        - Logit fusion remains the fixed prior [0.25, 0.25, 0.5] (no gate-based
          post-logit fusion), so we avoid previously observed negative effects
          of gated logit/feature fusion.
    """

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.num_experts = 3

        # Sample-dependent mask routing head (same idea as v13_nogate).
        self.mask_gate = nn.Sequential(
            nn.LayerNorm(dim * self.num_experts),
            nn.Linear(dim * self.num_experts, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, self.num_experts),
        )

        self.register_buffer("spec_prior", torch.full((self.num_experts,), 1.0 / self.num_experts, dtype=torch.float32))

    def specialization_loss(self, route_scales: torch.Tensor) -> torch.Tensor:
        """Encourage experts to specialize while remaining roughly balanced.

        Args:
            route_scales: [B, num_experts] mask strength before normalization.
        Returns:
            Scalar specialization loss.
        """
        # Normalize to probabilities per sample.
        eps = 1e-6
        p = route_scales / (route_scales.sum(dim=-1, keepdim=True) + eps)    # [B, E]

        # 1) Sharpness term: encourage low entropy (experts specialize on samples).
        entropy = -(p * (p + eps).log()).sum(dim=-1).mean()                 # scalar

        # 2) Balance term: avoid collapse to a single expert.
        usage = p.mean(dim=0)                                               # [E]
        balance = ((usage - self.spec_prior.to(usage.dtype)) ** 2).sum()    # scalar

        # Combine (weights can be tuned; start with equal weights).
        return entropy + balance

    def forward(self, input):
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]
        self._last_level_xyzs = [xyzs1.detach(), xyzs2.detach(), xyzs3.detach()]

        features1 = features1.permute(0, 1, 3, 2)
        features2 = features2.permute(0, 1, 3, 2)
        features3 = features3.permute(0, 1, 3, 2)

        B = features1.size(0)

        routing = getattr(self, 'routing_mode', 'sample')
        if routing == 'sample':
            embeddings = [features.mean(dim=(1, 2)) for features in (features1, features2, features3)]
            route_scales = 2.0 * torch.sigmoid(self.mask_gate(torch.cat(embeddings, dim=-1)))
        else:
            route_scales = features1.new_ones((B, 3))

        # Expert 1
        out1 = self.transformer1(xyzs1, features1, route_scale=route_scales[:, 0])
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        logits1 = self.mlp_head1(self.gmp1(out1).squeeze(-1))

        # Expert 2
        out2 = self.transformer2(xyzs2, features2, route_scale=route_scales[:, 1])
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        logits2 = self.mlp_head2(self.gap2(out2).squeeze(-1))

        # Expert 3
        out3 = self.transformer3(xyzs3, features3, route_scale=route_scales[:, 2])
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        logits3 = self.mlp_head3(self.gap3(out3).squeeze(-1))

        # Fixed prior fusion (same as ACTIVEPC).
        output = 0.25 * logits1 + 0.25 * logits2 + 0.5 * logits3

        # Record analysis tensors for evaluation / visualization.
        self._last_route_scale = route_scales.detach()
        self._last_branch_logits = torch.stack([logits1, logits2, logits3], dim=1).detach()
        self._last_fused_logits = output.detach()

        # Expert specialization loss (treated like lb_loss in training loop).
        if not getattr(self, 'use_bsl', True):
            return output
        return output, self.specialization_loss(route_scales)


class ACTIVEPC_MoE_v15_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v15: replace the tube embedding with Sensor-aware Oriented Adaptive EEQ."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv2(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v16_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v16: replace the tube embedding with ego-motion-aware EEQ."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv3(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v17_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v17: use depth/view-adaptive axis-aligned EEQ (MultilevelConv4)."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv4(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v18_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v18: keep v14 pipeline but use level-adaptive axis-aligned EEQ (MultilevelConv5)."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv5(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v19_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v19: keep v14 pipeline but use depth/view-adaptive radius EEQ (MultilevelConv6)."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv6(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v20_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v20: scheme A, view-prior modulates EEQ displacement only."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv7(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v21_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v21: scheme A+B, view-prior modulates EEQ displacement and scale."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv8(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v22_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v22: scheme B, view-prior modulates EEQ scale only."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv9(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v23_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v23: optimized scheme A with level-specific channel-wise residual gating."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv10(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v24_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v24: conservative scalar residual gating on coarse-level EEQ displacement."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv11(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v25_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v25: C-HR-EEQ, coarse-aware hierarchical residual calibration for EEQ."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv12(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v26_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v26: Per-level EEQ Scale — each hierarchy level has its own learnable scale_xyz."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv13(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v27_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v27: Per-level EEQ Scale + Learnable Spatio-Temporal Displacement Scale."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv14(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v28_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v28: Learnable Spatio-Temporal Displacement Scale (disp_scale only, shared EEQ)."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv15(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v29_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v29: Bounded residual EEQ scale (minimal and stable EEQ refinement)."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv16(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v31_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v31: v29 + tiny bounded temporal displacement gate."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv17(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v32_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v32: v29 + uncertainty-aware tiny EEQ scale adaptation."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv18(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v33_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v33: Distance-Adaptive EEQ with Linear(2,3) view-prior (9 new params, delta ±10%)."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv19(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max'
        )


class ACTIVEPC_MoE_v34_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v34: Ultra-minimal Distance-Adaptive EEQ with 3-param depth slope (delta ±5%)."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv20(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max',
            delta_strength=0.3
        )


class ACTIVEPC_MoE_v35_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v35: Per-level Distance-Adaptive EEQ (v26 per-level scale + v34 depth slope)."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv21(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max',
            delta_strength=0.3
        )


class ACTIVEPC_MoE_v36_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v36: Per-level DA-EEQ with level-specific depth signal (from sampled_xyz) + delta_strength=0.10."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv22(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max',
            delta_strength=0.3
        )


class ACTIVEPC_MoE_v37_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v37: Centered Linear DA-EEQ — fixes v34's uncentered depth signal."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv23(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max',
            delta_strength=0.3
        )


class ACTIVEPC_MoE_v38_nogate_special_loss(ACTIVEPC_MoE_v14_nogate_special_loss):
    """v38: Per-level Centered Linear DA-EEQ (v26 + v37), delta_strength=0.10."""

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        self.tube_embedding1 = MultilevelConv24(
            in_planes=0, mlp_planes=[dim], mlp_batch_norm=[False], mlp_activation=[False],
            spatial_kernel_size=[radius, nsamples], spatial_stride=2,
            temporal_kernel_size=temporal_kernel_size, temporal_stride=2, temporal_padding=[1, 0],
            operator='+', spatial_pooling='max', temporal_pooling='max',
            delta_strength=1
        )


# class ACTIVEPC_MoE_v9(ACTIVEPC):
#     """Heterogeneous MoE: Transformer (spatial) + Mamba (temporal) experts.

#     Inspired by PoseMoE's heterogeneous expert design. Unlike previous MoE
#     versions that use homogeneous Transformer experts differing only in input
#     granularity, this version introduces a fundamentally different expert
#     architecture — Mamba (State-Space Model) — to capture temporal dynamics.

#     Expert composition:
#         - Expert 1 (Transformer, fine):   Self-attention on 96 pts — spatial
#         - Expert 2 (Transformer, medium): Self-attention on 48 pts — spatial
#         - Expert 3 (Transformer, coarse): Self-attention on 24 pts — spatial
#         - Expert 4 (Mamba, temporal):     SSM on medium-level sequence — temporal

#     The heterogeneous design provides genuinely complementary inductive biases:
#         - Transformers: Global spatial relationships via self-attention
#           (which body parts are involved). Quadratic complexity, position-agnostic.
#         - Mamba: Temporal dynamics via state-space model
#           (how motion evolves over time). Linear complexity, sequential bias.

#     A gating network routes each sample to the optimal expert combination
#     based on whether the action is more spatially or temporally distinctive.
#     """
#     def __init__(self, radius, nsamples, spatial_stride,
#                  temporal_kernel_size, temporal_stride,
#                  dim, depth, heads, dim_head, dropout1,
#                  mlp_dim, num_classes, dropout2,
#                  num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
#         super().__init__(radius, nsamples, spatial_stride,
#                          temporal_kernel_size, temporal_stride,
#                          dim, depth, heads, dim_head, dropout1,
#                          mlp_dim, num_classes, dropout2,
#                          num_tokens_1, num_tokens_2, num_tokens_3)

#         self.num_experts = 4  # 3 Transformer + 1 Mamba

#         # Mamba temporal expert: Pre-LN + Mamba + residual, stacked
#         mamba_depth = 3
#         self.mamba_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(mamba_depth)])
#         self.mamba_blocks = nn.ModuleList([Mamba(d_model=dim) for _ in range(mamba_depth)])
#         self.mamba_pool = nn.AdaptiveMaxPool1d(1)
#         self.mlp_head_mamba = nn.Sequential(
#             nn.LayerNorm(dim),
#             nn.Linear(dim, mlp_dim),
#             nn.GELU(),
#             nn.Dropout(dropout2),
#             nn.Linear(mlp_dim, num_classes),
#         )

#         # Gate: routes between 4 experts based on pooled features
#         self.gate = nn.Sequential(
#             nn.Linear(dim * self.num_experts, dim // 4),
#             nn.GELU(),
#             nn.Linear(dim // 4, self.num_experts),
#         )
#         # softmax([0, 0, ln2, 0]) ≈ [0.2, 0.2, 0.4, 0.2]
#         nn.init.zeros_(self.gate[-1].weight)
#         with torch.no_grad():
#             self.gate[-1].bias.copy_(torch.tensor([0.0, 0.0, math.log(2.0), 0.0]))

#     def forward(self, input):
#         xyzs, features = self.tube_embedding1(input)
#         xyzs1, features1 = xyzs[1], features[1]
#         xyzs2, features2 = xyzs[2], features[2]
#         xyzs3, features3 = xyzs[3], features[3]

#         features1 = features1.permute(0, 1, 3, 2)
#         features2 = features2.permute(0, 1, 3, 2)
#         features3 = features3.permute(0, 1, 3, 2)

#         # === Spatial Expert 1: Transformer (fine, 96 pts) ===
#         out1 = self.transformer1(xyzs1, features1)
#         B, L, N, C = out1.shape
#         out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
#         feat1 = self.gmp1(out1).squeeze(-1)
#         logits1 = self.mlp_head1(feat1)

#         # === Spatial Expert 2: Transformer (medium, 48 pts) ===
#         out2 = self.transformer2(xyzs2, features2)
#         B, L, N, C = out2.shape
#         out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
#         feat2 = self.gap2(out2).squeeze(-1)
#         logits2 = self.mlp_head2(feat2)

#         # === Spatial Expert 3: Transformer (coarse, 24 pts) ===
#         out3 = self.transformer3(xyzs3, features3)
#         B, L, N, C = out3.shape
#         out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
#         feat3 = self.gap3(out3).squeeze(-1)
#         logits3 = self.mlp_head3(feat3)

#         # === Temporal Expert: Mamba (medium-level features) ===
#         # features2 is the raw embedding from tube_embedding (not modified by transformer2)
#         B_m, L_m, N_m, C_m = features2.shape
#         mamba_in = features2.contiguous().view(B_m, L_m * N_m, C_m)
#         x = mamba_in
#         for norm, mamba_block in zip(self.mamba_norms, self.mamba_blocks):
#             x = x + mamba_block(norm(x))
#         x = x.permute(0, 2, 1)
#         feat_mamba = self.mamba_pool(x).squeeze(-1)
#         logits_mamba = self.mlp_head_mamba(feat_mamba)

#         # === Gate: route based on pooled expert features (detached) ===
#         gate_input = torch.cat([
#             feat1.detach(), feat2.detach(), feat3.detach(), feat_mamba.detach()
#         ], dim=-1)
#         gate_weights = F.softmax(self.gate(gate_input), dim=-1)
#         self._last_gate_weights = gate_weights.detach()

#         # === Heterogeneous MoE fusion ===
#         output = (gate_weights[:, 0:1] * logits1 +
#                   gate_weights[:, 1:2] * logits2 +
#                   gate_weights[:, 2:3] * logits3 +
#                   gate_weights[:, 3:4] * logits_mamba)

#         return output


# class ACTIVEPC_MoE_v10(ACTIVEPC):
#     """Mask version + one Mamba branch (UST-SSM style), fixed 0.25 fusion, no gate.

#     Compared to mask (ACTIVEPC): only adds one extra branch that uses the same
#     Mamba structure as UST-SSM — Pre-LN + Mamba + residual, stacked (like
#     AggregationSSM's mixer part). No gating; four branches are fused with
#     fixed weight 0.25 each:

#         output = 0.25 * (logits1 + logits2 + logits3 + logits_mamba)

#     Branch composition:
#         - Branch 1–3: unchanged from mask (Transformer fine/medium/coarse)
#         - Branch 4: Mamba on medium-level sequence (B, L*N, C), same block
#           structure as UST-SSM (LayerNorm -> Mamba -> residual, repeated).

#     Note on UST-SSM vs mask (ACTIVEPC): They are not directly replaceable.
#     UST-SSM uses P4DConv + route/prompt + multi-branch AggregationSSM (STSAL+Mamba)
#     and temporal downsampling; ACTIVEPC uses MultilevelConv + 3 MaskedTransformers
#     and hierarchical logit fusion. Input/output shapes match (B,T,N,3) -> (B,C),
#     but backbone and weights are incompatible.
#     """
#     def __init__(self, radius, nsamples, spatial_stride,
#                  temporal_kernel_size, temporal_stride,
#                  dim, depth, heads, dim_head, dropout1,
#                  mlp_dim, num_classes, dropout2,
#                  num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
#         super().__init__(radius, nsamples, spatial_stride,
#                          temporal_kernel_size, temporal_stride,
#                          dim, depth, heads, dim_head, dropout1,
#                          mlp_dim, num_classes, dropout2,
#                          num_tokens_1, num_tokens_2, num_tokens_3)

#         # Mamba branch: same structure as UST-SSM (Pre-LN + Mamba + residual, stacked)
#         mamba_depth = 3
#         self.mamba_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(mamba_depth)])
#         self.mamba_blocks = nn.ModuleList([Mamba(d_model=dim) for _ in range(mamba_depth)])
#         self.mamba_pool = nn.AdaptiveMaxPool1d(1)
#         self.mlp_head_mamba = nn.Sequential(
#             nn.LayerNorm(dim),
#             nn.Linear(dim, mlp_dim),
#             nn.GELU(),
#             nn.Dropout(dropout2),
#             nn.Linear(mlp_dim, num_classes),
#         )

#     def forward(self, input):
#         xyzs, features = self.tube_embedding1(input)
#         xyzs1, features1 = xyzs[1], features[1]
#         xyzs2, features2 = xyzs[2], features[2]
#         xyzs3, features3 = xyzs[3], features[3]

#         features1 = features1.permute(0, 1, 3, 2)
#         features2 = features2.permute(0, 1, 3, 2)
#         features3 = features3.permute(0, 1, 3, 2)

#         # Branch 1: Transformer fine (same as mask)
#         out1 = self.transformer1(xyzs1, features1)
#         B, L, N, C = out1.shape
#         out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
#         logits1 = self.mlp_head1(self.gmp1(out1).squeeze(-1))

#         # Branch 2: Transformer medium (same as mask)
#         out2 = self.transformer2(xyzs2, features2)
#         B, L, N, C = out2.shape
#         out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
#         logits2 = self.mlp_head2(self.gap2(out2).squeeze(-1))

#         # Branch 3: Transformer coarse (same as mask)
#         out3 = self.transformer3(xyzs3, features3)
#         B, L, N, C = out3.shape
#         out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
#         logits3 = self.mlp_head3(self.gap3(out3).squeeze(-1))

#         # Branch 4: Mamba (UST-SSM style — Pre-LN + Mamba + residual, stacked)
#         B_m, L_m, N_m, C_m = features2.shape
#         mamba_in = features2.contiguous().view(B_m, L_m * N_m, C_m)
#         x = mamba_in
#         for norm, mamba_block in zip(self.mamba_norms, self.mamba_blocks):
#             x = x + mamba_block(norm(x))
#         x = x.permute(0, 2, 1)
#         feat_mamba = self.mamba_pool(x).squeeze(-1)
#         logits_mamba = self.mlp_head_mamba(feat_mamba)

#         # Fixed fusion: 0.25 per branch (no gate)
#         output = 0.25 * (logits1 + logits2 + logits3 + logits_mamba)
#         return output


# class ACTIVEPC_MoE_v11(ACTIVEPC):
#     """Mask + one branch using UST-SSM full processing (STSAL + Mamba), fixed 0.25 fusion.

#     Same as v10 but the Mamba branch is replaced by UST-SSM's full block:
#     AggregationSSM = STSAL (KNN spatial aggregation) + Mamba (temporal).
#     So the 4th branch is exactly UST's processing: center + features -> stacked
#     AggregationSSM(center, x) -> pool -> mlp_head. Fixed weights 0.25 each.
#     """
#     def __init__(self, radius, nsamples, spatial_stride,
#                  temporal_kernel_size, temporal_stride,
#                  dim, depth, heads, dim_head, dropout1,
#                  mlp_dim, num_classes, dropout2,
#                  num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
#         super().__init__(radius, nsamples, spatial_stride,
#                          temporal_kernel_size, temporal_stride,
#                          dim, depth, heads, dim_head, dropout1,
#                          mlp_dim, num_classes, dropout2,
#                          num_tokens_1, num_tokens_2, num_tokens_3)

#         # UST-SSM style branch: stacked AggregationSSM (STSAL + Mamba), same as UST
#         ssm_depth = 3
#         k_group_size = 8
#         self.ssm_blocks = nn.ModuleList([
#             AggregationSSM(dim=dim, k_group_size=k_group_size, drop_path=0.1)
#             for _ in range(ssm_depth)
#         ])
#         self.ssm_pool = nn.AdaptiveMaxPool1d(1)
#         self.mlp_head_ssm = nn.Sequential(
#             nn.LayerNorm(dim),
#             nn.Linear(dim, mlp_dim),
#             nn.GELU(),
#             nn.Dropout(dropout2),
#             nn.Linear(mlp_dim, num_classes),
#         )

#     def forward(self, input):
#         xyzs, features = self.tube_embedding1(input)
#         xyzs1, features1 = xyzs[1], features[1]
#         xyzs2, features2 = xyzs[2], features[2]
#         xyzs3, features3 = xyzs[3], features[3]

#         features1 = features1.permute(0, 1, 3, 2)
#         features2 = features2.permute(0, 1, 3, 2)
#         features3 = features3.permute(0, 1, 3, 2)

#         # Branch 1–3: same as mask
#         out1 = self.transformer1(xyzs1, features1)
#         B, L, N, C = out1.shape
#         out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
#         logits1 = self.mlp_head1(self.gmp1(out1).squeeze(-1))

#         out2 = self.transformer2(xyzs2, features2)
#         B, L, N, C = out2.shape
#         out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
#         logits2 = self.mlp_head2(self.gap2(out2).squeeze(-1))

#         out3 = self.transformer3(xyzs3, features3)
#         B, L, N, C = out3.shape
#         out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
#         logits3 = self.mlp_head3(self.gap3(out3).squeeze(-1))

#         # Branch 4: UST-SSM full processing (STSAL + Mamba), same as UST
#         B_m, L_m, N_m, C_m = features2.shape
#         center = xyzs2.contiguous().view(B_m, L_m * N_m, 3)
#         x = features2.contiguous().view(B_m, L_m * N_m, C_m)
#         for blk in self.ssm_blocks:
#             x = blk(center, x)
#         x = x.permute(0, 2, 1)
#         feat_ssm = self.ssm_pool(x).squeeze(-1)
#         logits_ssm = self.mlp_head_ssm(feat_ssm)

#         output = 0.25 * (logits1 + logits2 + logits3 + logits_ssm)
#         return output


# class ACTIVEPC_MoE_v12(ACTIVEPC_MoE_v11):
#     """v11 + gate: same 4 branches (3 Transformer + 1 UST-SSM AggregationSSM), gate-weighted fusion.

#     Same backbone as v11; replaces fixed 0.25 fusion with a gating network that
#     takes concatenated pooled features (detached) and outputs softmax weights.
#     Gate is initialized so that initial weights ≈ [0.25, 0.25, 0.25, 0.25].
#     """
#     def __init__(self, radius, nsamples, spatial_stride,
#                  temporal_kernel_size, temporal_stride,
#                  dim, depth, heads, dim_head, dropout1,
#                  mlp_dim, num_classes, dropout2,
#                  num_tokens_1=16, num_tokens_2=8, num_tokens_3=4):
#         super().__init__(radius, nsamples, spatial_stride,
#                          temporal_kernel_size, temporal_stride,
#                          dim, depth, heads, dim_head, dropout1,
#                          mlp_dim, num_classes, dropout2,
#                          num_tokens_1, num_tokens_2, num_tokens_3)

#         self.num_experts = 4
#         self.gate = nn.Sequential(
#             nn.Linear(dim * self.num_experts, dim // 4),
#             nn.GELU(),
#             nn.Linear(dim // 4, self.num_experts),
#         )
#         # softmax([0,0,0,0]) = [0.25, 0.25, 0.25, 0.25]
#         nn.init.zeros_(self.gate[-1].weight)
#         nn.init.zeros_(self.gate[-1].bias)

#     def forward(self, input):
#         xyzs, features = self.tube_embedding1(input)
#         xyzs1, features1 = xyzs[1], features[1]
#         xyzs2, features2 = xyzs[2], features[2]
#         xyzs3, features3 = xyzs[3], features[3]

#         features1 = features1.permute(0, 1, 3, 2)
#         features2 = features2.permute(0, 1, 3, 2)
#         features3 = features3.permute(0, 1, 3, 2)

#         # Branch 1–3: pooled features + logits (for gate input)
#         out1 = self.transformer1(xyzs1, features1)
#         B, L, N, C = out1.shape
#         out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
#         feat1 = self.gmp1(out1).squeeze(-1)
#         logits1 = self.mlp_head1(feat1)

#         out2 = self.transformer2(xyzs2, features2)
#         B, L, N, C = out2.shape
#         out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
#         feat2 = self.gap2(out2).squeeze(-1)
#         logits2 = self.mlp_head2(feat2)

#         out3 = self.transformer3(xyzs3, features3)
#         B, L, N, C = out3.shape
#         out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
#         feat3 = self.gap3(out3).squeeze(-1)
#         logits3 = self.mlp_head3(feat3)

#         # Branch 4: UST-SSM
#         B_m, L_m, N_m, C_m = features2.shape
#         center = xyzs2.contiguous().view(B_m, L_m * N_m, 3)
#         x = features2.contiguous().view(B_m, L_m * N_m, C_m)
#         for blk in self.ssm_blocks:
#             x = blk(center, x)
#         x = x.permute(0, 2, 1)
#         feat_ssm = self.ssm_pool(x).squeeze(-1)
#         logits_ssm = self.mlp_head_ssm(feat_ssm)

#         # Gate: route from pooled features (detached)
#         gate_input = torch.cat([
#             feat1.detach(), feat2.detach(), feat3.detach(), feat_ssm.detach()
#         ], dim=-1)
#         gate_weights = F.softmax(self.gate(gate_input), dim=-1)
#         self._last_gate_weights = gate_weights.detach()

#         output = (gate_weights[:, 0:1] * logits1 +
#                   gate_weights[:, 1:2] * logits2 +
#                   gate_weights[:, 2:3] * logits3 +
#                   gate_weights[:, 3:4] * logits_ssm)
#         return output


# =============================================================================
# v39: v38 + SA-MR fixes (A entropy/balance + B mask_scale floor + C tau anneal)
# =============================================================================
class ACTIVEPC_MoE_v39_nogate_special_loss(ACTIVEPC_MoE_v38_nogate_special_loss):
    """v39: same DA-EEQ tube as v38, but replaces every MaskedTransformer with
    MaskedTransformerV2 (router entropy+balance loss, lower-bounded mask_scale,
    annealed gumbel temperature).

    The forward returns ``(logits, total_aux_loss)`` where
        total_aux_loss = spec_loss(route_scales)        # original BSL
                       + router_aux_weight * sum_l router_loss_l
    so the caller's existing  `loss = ce + lb_weight * lb_loss`  pipeline keeps
    working unchanged (we just lump the new term into ``lb_loss``).

    Diagnostics:
        * ``self._last_router_stats``  : list[3] dicts  (per-layer telemetry)
        * ``self._last_route_scale``   : same as v14/v38 (per-sample mask scaler)
        * ``self.summarize_router_health()`` -> short str for logging
    """

    # default relative weight of the *summed* router loss inside spec_loss.
    DEFAULT_ROUTER_AUX_WEIGHT = 0.1

    def __init__(self, radius, nsamples, spatial_stride,
                 temporal_kernel_size, temporal_stride,
                 dim, depth, heads, dim_head, dropout1,
                 mlp_dim, num_classes, dropout2,
                 num_tokens_1=16, num_tokens_2=8, num_tokens_3=4,
                 mask_scale_min: float = 1.0,
                 mask_scale_init: float = 5.0,
                 tau_init: float = 1.0,
                 tau_min: float = 0.3,
                 router_entropy_weight: float = 1.0,
                 router_balance_weight: float = 1.0,
                 router_aux_weight: float = None):
        super().__init__(radius, nsamples, spatial_stride,
                         temporal_kernel_size, temporal_stride,
                         dim, depth, heads, dim_head, dropout1,
                         mlp_dim, num_classes, dropout2,
                         num_tokens_1, num_tokens_2, num_tokens_3)

        # Replace v38's three MaskedTransformer with the V2 variant
        from transformer_v1 import MaskedTransformerV2
        common = dict(
            mask_scale_min=mask_scale_min,
            mask_scale_init=mask_scale_init,
            tau_init=tau_init,
            tau_min=tau_min,
            router_entropy_weight=router_entropy_weight,
            router_balance_weight=router_balance_weight,
        )
        self.transformer1 = MaskedTransformerV2(
            dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_1,
            dropout=dropout1, **common,
        )
        self.transformer2 = MaskedTransformerV2(
            dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_2,
            dropout=dropout1, **common,
        )
        self.transformer3 = MaskedTransformerV2(
            dim, depth, heads, dim_head, mlp_dim, num_tokens=num_tokens_3,
            dropout=dropout1, **common,
        )

        # Hyperparams stored for diagnostics / introspection
        self.router_aux_weight = (
            router_aux_weight if router_aux_weight is not None
            else self.DEFAULT_ROUTER_AUX_WEIGHT
        )
        self.tau_init = tau_init
        self.tau_min = tau_min

    # ------------------------------------------------------------------
    # Tau annealing -- called by the training loop once per epoch.
    # ------------------------------------------------------------------
    def set_routing_state(self, epoch: int, total_epochs: int):
        """Linear anneal of gumbel tau from `tau_init` to `tau_min`."""
        if total_epochs <= 1:
            tau = self.tau_min
        else:
            frac = min(max(epoch / float(total_epochs - 1), 0.0), 1.0)
            tau = self.tau_init + (self.tau_min - self.tau_init) * frac
        for tr in (self.transformer1, self.transformer2, self.transformer3):
            tr.set_tau(tau)
        return tau

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, input):
        xyzs, features = self.tube_embedding1(input)
        xyzs1, features1 = xyzs[1], features[1]
        xyzs2, features2 = xyzs[2], features[2]
        xyzs3, features3 = xyzs[3], features[3]
        self._last_level_xyzs = [xyzs1.detach(), xyzs2.detach(), xyzs3.detach()]

        features1 = features1.permute(0, 1, 3, 2)
        features2 = features2.permute(0, 1, 3, 2)
        features3 = features3.permute(0, 1, 3, 2)

        B = features1.size(0)

        # Per-sample mask strength (BSL gate)
        emb1 = features1.mean(dim=(1, 2))
        emb2 = features2.mean(dim=(1, 2))
        emb3 = features3.mean(dim=(1, 2))
        gate_input = torch.cat([emb1, emb2, emb3], dim=-1)
        mask_logits = self.mask_gate(gate_input)
        route_scales = 2.0 * torch.sigmoid(mask_logits)               # [B, 3]

        # Branch 1
        out1, router_loss1 = self.transformer1(xyzs1, features1, route_scale=route_scales[:, 0])
        B, L, N, C = out1.shape
        out1 = out1.reshape(B, L * N, C).permute(0, 2, 1)
        logits1 = self.mlp_head1(self.gmp1(out1).squeeze(-1))

        # Branch 2
        out2, router_loss2 = self.transformer2(xyzs2, features2, route_scale=route_scales[:, 1])
        B, L, N, C = out2.shape
        out2 = out2.reshape(B, L * N, C).permute(0, 2, 1)
        logits2 = self.mlp_head2(self.gap2(out2).squeeze(-1))

        # Branch 3
        out3, router_loss3 = self.transformer3(xyzs3, features3, route_scale=route_scales[:, 2])
        B, L, N, C = out3.shape
        out3 = out3.reshape(B, L * N, C).permute(0, 2, 1)
        logits3 = self.mlp_head3(self.gap3(out3).squeeze(-1))

        # Fusion (fixed prior, same as v14/v38)
        output = 0.25 * logits1 + 0.25 * logits2 + 0.5 * logits3

        self._last_route_scale = route_scales.detach()
        self._last_branch_logits = torch.stack([logits1, logits2, logits3], dim=1).detach()
        self._last_fused_logits = output.detach()
        self._last_router_stats = [
            self.transformer1._last_router_stats,
            self.transformer2._last_router_stats,
            self.transformer3._last_router_stats,
        ]
        # Also expose the bare router-level losses for diagnostics
        self._last_router_losses = torch.stack(
            [router_loss1.detach(), router_loss2.detach(), router_loss3.detach()]
        )

        # Compose total aux loss
        spec_loss = self.specialization_loss(route_scales)
        router_loss = router_loss1 + router_loss2 + router_loss3
        total_aux = spec_loss + self.router_aux_weight * router_loss
        self._last_spec_loss = spec_loss.detach()
        self._last_router_loss_sum = router_loss.detach()
        return output, total_aux

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------
    def summarize_router_health(self) -> str:
        """One-line per-layer router health summary, callable after a forward."""
        if not hasattr(self, '_last_router_stats') or self._last_router_stats is None:
            return '<router stats unavailable>'
        parts = []
        for li, st in enumerate(self._last_router_stats, start=1):
            K = int(st['level_K'])
            H = float(st['mean_token_entropy'])
            Hmax = float(st['max_token_entropy'])
            uK = float(st['usage_max'])
            actk = float(st['active_cluster_mean'])
            peak = float(st['peak_frac'])
            mse = float(st['mask_scale_eff'])
            tau = float(st['tau'])
            ls = float(st['logits_std'])
            parts.append(
                f'L{li}(K={K}) H={H:.2f}/{Hmax:.2f} '
                f'use_max={uK:.2f} active={actk:.1f}/{K} '
                f'peak={peak:.2f} ms={mse:.2f} tau={tau:.2f} ls={ls:.3f}'
            )
        return ' | '.join(parts)
