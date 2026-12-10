import math

import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x) + x

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.spatial_op = nn.Linear(3, dim_head, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, xyzs, features, attn_mask=None):
        b, l, n, _, h = *features.shape, self.heads

        norm_features = self.norm(features)
        qkv = self.to_qkv(norm_features).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b l n (h d) -> b h (l n) d', h = h), qkv)                           

        xyzs_flatten = rearrange(xyzs, 'b l n d -> b (l n) d')                                                      # [b, m, 3]

        delta_xyzs = torch.unsqueeze(input=xyzs_flatten, dim=1) - torch.unsqueeze(input=xyzs_flatten, dim=2)        # [b, m, m, 3]

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale                                             # [b, h, m, m]
        dots_before_mask = dots

        # Apply routing-based attention mask if provided
        if attn_mask is not None:
            dots = dots + attn_mask.unsqueeze(1)                                                                      # [b, 1, m, m] broadcast to all heads

        attn = dots.softmax(dim=-1)
        if getattr(self, 'record_attention', False):
            self._last_attn_before_mask = dots_before_mask.softmax(dim=-1).detach()
            self._last_attn_after_mask = attn.detach()
            self._last_attn_delta = (attn - self._last_attn_before_mask).detach()

        v = einsum('b h i j, b h j d -> b h i d', attn, v)                                                          # [b, h, m, d]

        attn = torch.unsqueeze(input=attn, dim=4)                                                                   # [b, h, m, m, 1]
        delta_xyzs = torch.unsqueeze(input=delta_xyzs, dim=1)                                                       # [b, 1, m, m, 3]
        delta_xyzs = torch.sum(input=attn*delta_xyzs, dim=3, keepdim=False)                                         

        displacement_features = self.spatial_op(delta_xyzs)                                                         # [b, h, m, d]

        out = v + displacement_features
        out = rearrange(out, 'b h m d -> b m (h d)')
        out =  self.to_out(out)
        out = rearrange(out, 'b (l n) d -> b l n d', l=l, n=n)
        return out + features
    



class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ]))

    def forward(self, xyzs, features, route_scale=None):
        for attn, ff in self.layers:
            features = attn(xyzs, features)
            features = ff(features)
        return features


class TokenRouter(nn.Module):
    """Lightweight routing network that assigns each point to a semantic token.
    
    Inspired by UST-SSM's clustering approach, this module learns to group
    similar points together for constructing automatic attention masks.
    
    Args:
        dim: input feature dimension
        num_tokens: number of semantic token clusters
    """
    def __init__(self, dim, num_tokens):
        super().__init__()
        self.num_tokens = num_tokens
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, num_tokens),
        )
    
    def forward(self, features):
        """
        Args:
            features: [B, M, C] flattened point features
        Returns:
            logits: [B, M, num_tokens] token assignment logits
        """
        return self.net(features)


class MaskedTransformer(nn.Module):
    """Transformer with learned routing-based attention mask.
    
    Uses a token router (inspired by UST-SSM's clustering) to assign each point 
    to semantic tokens via Gumbel-Softmax, then constructs a soft attention mask 
    where same-token points have full attention and different-token points are 
    penalized. Different granularity levels use different numbers of tokens, 
    enabling granularity-adaptive attention patterns.
    
    Args:
        dim: feature dimension
        depth: number of transformer layers
        heads: number of attention heads
        dim_head: dimension per attention head
        mlp_dim: FFN hidden dimension
        num_tokens: number of semantic tokens for routing (controls mask granularity)
        dropout: dropout rate
    """
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, num_tokens, dropout=0.):
        super().__init__()
        self.router = TokenRouter(dim, num_tokens)
        self.mask_scale = nn.Parameter(torch.tensor(5.0))   # learnable penalty scale for cross-token attention
        self.num_tokens = num_tokens
        self.record_routing = False
        self.record_attention = False
        
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout)
            ]))

    def forward(self, xyzs, features, route_scale=None):
        """
        Args:
            xyzs: [B, L, N, 3] point coordinates
            features: [B, L, N, C] point features
            route_scale: optional [B] / [B,1] / [B,1,1] tensor to scale
                mask strength per sample. 1.0 means default behavior.
        Returns:
            features: [B, L, N, C] updated features
        """
        b, l, n, c = features.shape
        
        if getattr(self, 'disable_token_mask', False):
            for attn, ff in self.layers:
                features = ff(attn(xyzs, features, attn_mask=None))
            return features

        # Flatten features for routing
        feat_flat = rearrange(features, 'b l n c -> b (l n) c')
        
        # Token routing: assign each point to a semantic cluster
        logits = self.router(feat_flat)                                            # [B, M, num_tokens]
        
        if self.training:
            # Gumbel-Softmax: discrete assignment with straight-through gradient
            assignment = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)      # [B, M, num_tokens]
        else:
            # Hard assignment during evaluation
            idx = logits.argmax(dim=-1)                                            # [B, M]
            assignment = F.one_hot(idx, num_classes=self.num_tokens).float()        # [B, M, num_tokens]
        
        # Compute affinity matrix: 1 for same-token pairs, 0 for different-token pairs
        affinity = torch.bmm(assignment, assignment.transpose(1, 2))               # [B, M, M]
        if self.record_routing:
            self._last_router_logits = logits.detach()
            self._last_assignment = assignment.detach()
            self._last_affinity = affinity.detach()
        
        # Convert to attention mask bias:
        # same-token pairs  -> (1-1)*scale = 0      (no penalty)
        # cross-token pairs -> (0-1)*scale = -scale  (penalized)
        attn_mask = (affinity - 1.0) * self.mask_scale                             # [B, M, M]
        if route_scale is not None:
            if route_scale.dim() == 1:
                route_scale = route_scale.view(b, 1, 1)
            elif route_scale.dim() == 2:
                route_scale = route_scale.view(b, route_scale.shape[1], 1)
            attn_mask = attn_mask * route_scale
        if self.record_routing:
            self._last_attn_mask = attn_mask.detach()
        
        for attn, ff in self.layers:
            attn.record_attention = self.record_attention
            features = attn(xyzs, features, attn_mask=attn_mask)
            features = ff(features)
        return features


# class Residual(nn.Module):
#     def __init__(self, fn):
#         super().__init__()
#         self.fn = fn
#     def forward(self, x, **kwargs):
#         return self.fn(x, **kwargs) + x

# class PreNorm(nn.Module):
#     def __init__(self, dim, fn):
#         super().__init__()
#         self.norm = nn.LayerNorm(dim)
#         self.fn = fn
#     def forward(self, x, **kwargs):
#         return self.fn(self.norm(x), **kwargs)
    

# class Attention(nn.Module):
#     def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
#         super().__init__()
#         inner_dim = dim_head *  heads
#         project_out = not (heads == 1 and dim_head == dim)

#         self.heads = heads
#         self.scale = dim_head ** -0.5

#         self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

#         self.to_out = nn.Sequential(
#             nn.Linear(inner_dim, dim),
#             nn.GELU(),
#             nn.Dropout(dropout)
#         ) if project_out else nn.Identity()

#     def forward(self, x):
#         b, n, _, h = *x.shape, self.heads
#         qkv = self.to_qkv(x).chunk(3, dim = -1)
#         q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)

#         dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

#         attn = dots.softmax(dim=-1)

#         out = einsum('b h i j, b h j d -> b h i d', attn, v)
#         out = rearrange(out, 'b h n d -> b n (h d)')
#         out =  self.to_out(out)
#         return out


# class Transformer(nn.Module):
#     def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
#         super().__init__()
#         self.layers = nn.ModuleList([])
#         for _ in range(depth):
            # self.layers.append(nn.ModuleList([
            #     Residual(PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = 0.))),
            #     Residual(PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout)))
            # ]))
#     def forward(self, x):
#         for attn, ff in self.layers:
#             x = attn(x)
#             x = ff(x)


# =============================================================================
# v39 fix: MaskedTransformerV2
# =============================================================================
# Issues observed on v38 ckpt (verified empirically):
#   * `mask_scale` collapsed from init=5.0 to ~0.32 (attention essentially un-masked)
#   * `TokenRouter` last Linear stayed at init noise (logits std ~0.002), so at
#     eval time argmax always picks the same cluster (1/K active), and at train
#     time gumbel(tau=1) noise (~O(1)) overrides logits -> assignment is random.
# Fixes (A+B+C):
#   A. Router-level regularization (entropy + load-balance) returned alongside
#      the features so the training loop can backprop a real signal into router.
#   B. `mask_scale = mask_scale_min + softplus(raw_param)`, lower-bounded by
#      `mask_scale_min` (default 1.0) so attention cannot "escape" to unmasked.
#   C. Gumbel temperature `tau` is a buffer that the training loop can anneal
#      from 1.0 -> tau_min (default 0.3), so logits eventually dominate the
#      noise. Eval-time path is unchanged (argmax) for backwards compatibility.
# Also exposes rich diagnostics through `_last_router_stats` for log-based
# crash detection (utilization, peak prob, mean entropy, fraction of tokens at
# the dominant cluster, mask_scale_eff, current tau).
class MaskedTransformerV2(nn.Module):
    """v2: same interface as MaskedTransformer but with the three SA-MR fixes.

    Args:
        dim: feature dim
        depth: number of transformer layers
        heads / dim_head / mlp_dim / dropout: same as MaskedTransformer
        num_tokens: K, number of routing clusters at this level
        mask_scale_min: lower bound for mask_scale (fix B)
        mask_scale_init: initial *effective* mask_scale (after softplus + min)
        tau_init / tau_min: gumbel-softmax temperature schedule (fix C)
        router_entropy_weight / router_balance_weight: relative weights inside
            the per-layer router_loss returned to the caller (fix A)
    """

    def __init__(
        self,
        dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        num_tokens,
        dropout=0.0,
        mask_scale_min: float = 1.0,
        mask_scale_init: float = 5.0,
        tau_init: float = 1.0,
        tau_min: float = 0.3,
        router_entropy_weight: float = 1.0,
        router_balance_weight: float = 1.0,
    ):
        super().__init__()
        self.router = TokenRouter(dim, num_tokens)
        self.num_tokens = num_tokens

        # ---- fix B: lower-bounded mask_scale ----------------------------------
        # mask_scale_eff = mask_scale_min + softplus(raw)
        # solve raw such that softplus(raw) = mask_scale_init - mask_scale_min
        target = max(mask_scale_init - mask_scale_min, 1e-3)
        # softplus^{-1}(x) = ln(exp(x) - 1)  (numerically stable for x in [1e-3, 10])
        raw_init = math.log(math.expm1(target)) if target < 20.0 else target
        self.mask_scale_min = float(mask_scale_min)
        self._mask_scale_raw = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))

        # ---- fix C: scheduled gumbel temperature ------------------------------
        self.register_buffer('gumbel_tau', torch.tensor(float(tau_init)))
        self.tau_init = float(tau_init)
        self.tau_min = float(tau_min)

        # ---- fix A: router-loss weights ---------------------------------------
        self.router_entropy_weight = float(router_entropy_weight)
        self.router_balance_weight = float(router_balance_weight)

        # diagnostics flags
        self.record_routing = False
        self.record_attention = False

        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
                for _ in range(depth)
            ]
        )

    # ------------------------------------------------------------------ utils
    @property
    def mask_scale_eff(self) -> torch.Tensor:
        return self.mask_scale_min + F.softplus(self._mask_scale_raw)

    def set_tau(self, tau: float):
        """Externally set gumbel temperature (called by training loop)."""
        self.gumbel_tau.fill_(float(max(tau, self.tau_min)))

    # ---------------------------------------------------------------- forward
    def forward(self, xyzs, features, route_scale=None):
        """
        Args:
            xyzs:     [B, L, N, 3]
            features: [B, L, N, C]
            route_scale: [B] / [B,1] / [B,1,1]  per-sample mask-strength scaler
        Returns:
            features: [B, L, N, C]
            router_loss: scalar tensor (entropy + balance), see fix A
        """
        b, l, n, c = features.shape
        K = self.num_tokens
        eps = 1e-8

        feat_flat = rearrange(features, 'b l n c -> b (l n) c')      # [B, M, C]
        logits = self.router(feat_flat)                              # [B, M, K]

        # --- assignment ---------------------------------------------------
        if self.training:
            tau = float(self.gumbel_tau.item())
            assignment = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
        else:
            idx = logits.argmax(dim=-1)
            assignment = F.one_hot(idx, num_classes=K).float()

        # --- router_loss (fix A): entropy + load-balance -----------------
        # Soft prob for regularization (always defined, regardless of train/eval)
        prob = F.softmax(logits, dim=-1)                              # [B, M, K]
        ent_per_token = -(prob * (prob + eps).log()).sum(dim=-1)      # [B, M]
        ent_mean = ent_per_token.mean()                               # encourage SHARP -> minimize
        # cluster utilization across all tokens in a batch
        usage = prob.mean(dim=(0, 1))                                 # [K]
        balance = ((usage - 1.0 / K) ** 2).sum() * K                  # MSE * K, scale-stable
        router_loss = (
            self.router_entropy_weight * ent_mean
            + self.router_balance_weight * balance
        )

        # --- attention mask -----------------------------------------------
        affinity = torch.bmm(assignment, assignment.transpose(1, 2)) # [B, M, M]
        attn_mask = (affinity - 1.0) * self.mask_scale_eff           # [B, M, M]
        if route_scale is not None:
            if route_scale.dim() == 1:
                route_scale = route_scale.view(b, 1, 1)
            elif route_scale.dim() == 2:
                route_scale = route_scale.view(b, route_scale.shape[1], 1)
            attn_mask = attn_mask * route_scale

        # --- diagnostics --------------------------------------------------
        with torch.no_grad():
            hard_idx = assignment.argmax(dim=-1)                       # [B, M]
            # active clusters per sample
            active_per_sample = torch.tensor(
                [len(torch.unique(hard_idx[bi])) for bi in range(b)],
                device=logits.device, dtype=torch.float32,
            )
            # peak occupancy: max fraction of tokens hitting the same cluster
            counts = F.one_hot(hard_idx, num_classes=K).sum(dim=1).float()  # [B, K]
            peak_frac = (counts.max(dim=-1).values / max(1, hard_idx.shape[1])).mean()
            usage_global = usage.detach()
            self._last_router_stats = {
                'level_K': K,
                'mean_token_entropy': ent_mean.detach(),
                'max_token_entropy': torch.tensor(math.log(K), device=logits.device),
                'usage': usage_global,                                # [K]
                'usage_max': usage_global.max(),
                'usage_min': usage_global.min(),
                'active_cluster_mean': active_per_sample.mean(),
                'peak_frac': peak_frac,
                'mask_scale_eff': self.mask_scale_eff.detach(),
                'tau': self.gumbel_tau.detach(),
                'logits_std': logits.detach().std(),
            }
            if self.record_routing:
                self._last_router_logits = logits.detach()
                self._last_assignment = assignment.detach()
                self._last_affinity = affinity.detach()
                self._last_attn_mask = attn_mask.detach()

        for attn, ff in self.layers:
            attn.record_attention = self.record_attention
            features = attn(xyzs, features, attn_mask=attn_mask)
            features = ff(features)
        return features, router_loss
#         return x