"""Self-Excluded Contrast Module (SECM).

Operates on L2-normalized input frame features with a local temporal exclusion
window to retrieve distant references, contrasting appearance and local
temporal dynamics under BPCM context guidance.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def _safe_l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Numerically stable L2 norm."""
    return (x.square().sum(dim=-1, keepdim=True) + eps * eps).sqrt() - eps


def _safe_rms_diff(a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    """Numerically stable per-frame RMS distance."""
    return ((a - b).square().mean(dim=-1, keepdim=True) + eps * eps).sqrt() - eps


def _safe_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Numerically stable per-frame RMS magnitude."""
    return (x.square().mean(dim=-1, keepdim=True) + eps * eps).sqrt() - eps


class SequenceChannelDropout(nn.Module):
    """Sequence-consistent channel dropout shared across all T frames of a video."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        if not 0.0 <= float(p) < 1.0:
            raise ValueError("SequenceChannelDropout p must be in [0, 1).")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((1, x.shape[-1])).bernoulli_(keep).div_(keep)
        return x * mask


class LocalDynamicsEncoder(nn.Module):
    """Bidirectional first-order temporal differences at offsets s in {1, 2}."""

    def __init__(self, raw_dim: int = 1024, subspace_dim: int = 32, eps: float = 1e-6):
        super().__init__()
        if subspace_dim < 8 or subspace_dim % 4 != 0:
            raise ValueError("subspace_dim must be >= 8 and divisible by 4.")
        self.raw_dim = int(raw_dim)
        self.subspace_dim = int(subspace_dim)
        self.eps = float(eps)
        self.scale = math.sqrt(float(raw_dim))
        branch_dim = subspace_dim // 4 - 1
        self.proj_step1 = nn.Linear(raw_dim, branch_dim, bias=False)
        self.proj_step2 = nn.Linear(raw_dim, branch_dim, bias=False)

    def forward(self, unit_raw: torch.Tensor) -> torch.Tensor:
        if unit_raw.ndim != 2 or unit_raw.shape[-1] != self.raw_dim or unit_raw.shape[0] < 1:
            raise ValueError(f"Expected [T, {self.raw_dim}] normalized input features.")
        t = unit_raw.shape[0]
        idx = torch.arange(t, device=unit_raw.device)

        p1 = unit_raw - unit_raw[(idx - 1).clamp_min(0)]
        f1 = unit_raw[(idx + 1).clamp_max(t - 1)] - unit_raw
        p2 = unit_raw - unit_raw[(idx - 2).clamp_min(0)]
        f2 = unit_raw[(idx + 2).clamp_max(t - 1)] - unit_raw

        raw_dyn = torch.cat(
            (
                F.gelu(self.proj_step1(p1 * self.scale)),
                _safe_l2_norm(p1, self.eps),
                F.gelu(self.proj_step1(f1 * self.scale)),
                _safe_l2_norm(f1, self.eps),
                F.gelu(self.proj_step2(p2 * self.scale)),
                _safe_l2_norm(p2, self.eps),
                F.gelu(self.proj_step2(f2 * self.scale)),
                _safe_l2_norm(f2, self.eps),
            ),
            dim=-1,
        )
        video_rms = raw_dyn.square().mean().clamp_min(self.eps ** 2).sqrt()
        return raw_dyn / video_rms


class SelfExcludedReferenceAttention(nn.Module):
    """Retrieve temporally distant references while masking |j - i| <= r_eff."""

    def __init__(self, subspace_dim: int = 32, exclude_radius: int = 8, eps: float = 1e-6):
        super().__init__()
        if subspace_dim < 1:
            raise ValueError("subspace_dim must be positive.")
        if exclude_radius < 0:
            raise ValueError("exclude_radius must be non-negative.")
        self.subspace_dim = int(subspace_dim)
        self.exclude_radius = int(exclude_radius)
        self.min_scale = 1.0
        self.max_scale = float(subspace_dim)
        self.eps = float(eps)

        self.query_delta = nn.Linear(subspace_dim, subspace_dim, bias=False)
        self.key_delta = nn.Linear(subspace_dim, subspace_dim, bias=False)
        nn.init.zeros_(self.query_delta.weight)
        nn.init.zeros_(self.key_delta.weight)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(math.sqrt(float(subspace_dim)))))

        self.visual_value = nn.Linear(subspace_dim, subspace_dim, bias=False)
        self.change_value = nn.Linear(subspace_dim, subspace_dim, bias=False)
        nn.init.orthogonal_(self.visual_value.weight)
        nn.init.orthogonal_(self.change_value.weight)

    def current_scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(self.min_scale, self.max_scale)

    def effective_radius(self, frame_count: int) -> int:
        if frame_count <= 1:
            return 0
        return min(self.exclude_radius, max(0, (frame_count - 1) // 4))

    def exclusion_mask(self, frame_count: int, device: torch.device) -> torch.Tensor:
        radius = self.effective_radius(frame_count)
        idx = torch.arange(frame_count, device=device)
        return (idx[:, None] - idx[None, :]).abs() <= radius

    def affinity(self, visual: torch.Tensor) -> torch.Tensor:
        if visual.ndim != 2 or visual.shape[-1] != self.subspace_dim or visual.shape[0] < 1:
            raise ValueError("visual must have nonempty [T, subspace_dim] shape.")
        t = visual.shape[0]
        if t == 1:
            return visual.new_zeros((1, 1))
        q_raw = visual + self.query_delta(visual)
        k_raw = visual + self.key_delta(visual)
        query = F.normalize(q_raw - q_raw.mean(0, keepdim=True), dim=-1, eps=self.eps)
        key = F.normalize(k_raw - k_raw.mean(0, keepdim=True), dim=-1, eps=self.eps)
        logits = (query @ key.T) * self.current_scale()
        mask = self.exclusion_mask(t, visual.device)
        logits = logits.masked_fill(mask, -torch.inf)
        return torch.softmax(logits, dim=-1)

    def forward(
        self,
        visual: torch.Tensor,
        dynamics: torch.Tensor,
        return_diagnostics: bool = False,
        affinity: torch.Tensor = None,
    ):
        if visual.ndim != 2 or visual.shape[-1] != self.subspace_dim or dynamics.shape != visual.shape:
            raise ValueError("visual and dynamics must have matching [T, subspace_dim] shapes.")
        weights = self.affinity(visual) if affinity is None else affinity
        if weights.shape != (visual.shape[0], visual.shape[0]):
            raise ValueError("affinity must have shape [T, T].")

        visual_cand = self.visual_value(visual)
        dynamics_cand = self.change_value(dynamics)
        if visual.shape[0] == 1:
            visual_ref = visual_cand.new_zeros((1, self.subspace_dim))
            dynamics_ref = dynamics_cand.new_zeros((1, self.subspace_dim))
        else:
            visual_ref = weights @ visual_cand
            dynamics_ref = weights @ dynamics_cand

        if not return_diagnostics:
            return weights, visual_cand, visual_ref, dynamics_cand, dynamics_ref

        with torch.no_grad():
            t = visual.shape[0]
            mask = self.exclusion_mask(t, visual.device)
            valid_counts = (~mask).sum(-1).clamp_min(1).to(weights.dtype)
            ent = -(weights * weights.clamp_min(self.eps).log()).sum(-1)
            denom = valid_counts.clamp_min(2.0).log()
            norm_ent = torch.where(valid_counts > 1.0, ent / denom, torch.zeros_like(ent))
            excluded_max = weights[mask].abs().max() if mask.any() else weights.new_zeros(())
            stats = {
                "ref_weight_entropy": norm_ent.mean(),
                "ref_excluded_weight_max": excluded_max,
                "ref_effective_radius": weights.new_tensor(self.effective_radius(t)),
                "ref_logit_scale": self.current_scale(),
            }
        return (
            weights,
            visual_cand,
            visual_ref,
            dynamics_cand,
            dynamics_ref,
            {k: v.detach() for k, v in stats.items()},
        )


class AdaptiveViewFusion(nn.Module):
    """Context-guided multi-head softmax fusion of appearance and dynamics contrast."""

    def __init__(self, subspace_dim: int = 32, num_heads: int = 4, dropout: float = 0.2, eps: float = 1e-6):
        super().__init__()
        if subspace_dim < 4 or num_heads < 1 or subspace_dim % num_heads != 0:
            raise ValueError("subspace_dim must be divisible by num_heads.")
        self.subspace_dim = int(subspace_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.subspace_dim // self.num_heads

        self.candidate = nn.Sequential(
            nn.Linear(subspace_dim, subspace_dim),
            nn.LayerNorm(subspace_dim, eps=eps),
        )
        self.norm_visual = nn.LayerNorm(subspace_dim, eps=eps)
        self.norm_change = nn.LayerNorm(subspace_dim, eps=eps)
        self.gate = nn.Sequential(
            nn.Linear(3 * subspace_dim, subspace_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(subspace_dim, 2 * self.num_heads),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

        self.out_proj = nn.Linear(subspace_dim, subspace_dim)
        self.norm_fusion = nn.LayerNorm(subspace_dim, eps=eps)
        self.feed_forward = nn.Sequential(
            nn.Linear(subspace_dim, 2 * subspace_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(2 * subspace_dim, subspace_dim),
        )
        self.norm_ffn = nn.LayerNorm(subspace_dim, eps=eps)

    def forward(
        self,
        context_query: torch.Tensor,
        appearance_contrast: torch.Tensor,
        dynamics_contrast: torch.Tensor,
        return_diagnostics: bool = False,
    ):
        t = context_query.shape[0]
        query = self.candidate(context_query)
        vis = self.norm_visual(appearance_contrast)
        dyn = self.norm_change(dynamics_contrast)

        gate_logits = self.gate(torch.cat((query, vis, dyn), dim=-1)).view(t, self.num_heads, 2)
        gates = torch.softmax(gate_logits, dim=-1)
        g_v = gates[..., 0:1]
        g_p = gates[..., 1:2]

        vis_h = vis.view(t, self.num_heads, self.head_dim)
        dyn_h = dyn.view(t, self.num_heads, self.head_dim)
        fused = self.out_proj((g_v * vis_h + g_p * dyn_h).reshape(t, self.subspace_dim))

        state = self.norm_fusion(query + fused)
        state = self.norm_ffn(state + self.feed_forward(state))
        if return_diagnostics:
            return state, gates.detach()
        return state


class DualViewContrast(nn.Module):
    """Dual-view relational + scalar geometric comparison fused under context queries."""

    def __init__(self, subspace_dim: int = 32, num_heads: int = 4, dropout: float = 0.2, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.visual_dir = nn.Sequential(
            nn.Linear(4 * subspace_dim, subspace_dim),
            nn.GELU(),
            nn.LayerNorm(subspace_dim, eps=eps),
        )
        self.visual_mag = nn.Sequential(
            nn.Linear(3, subspace_dim),
            nn.GELU(),
            nn.LayerNorm(subspace_dim, eps=eps),
        )
        self.visual_norm = nn.LayerNorm(subspace_dim, eps=eps)

        self.change_dir = nn.Sequential(
            nn.Linear(4 * subspace_dim, subspace_dim),
            nn.GELU(),
            nn.LayerNorm(subspace_dim, eps=eps),
        )
        self.change_mag = nn.Sequential(
            nn.Linear(2, subspace_dim),
            nn.GELU(),
            nn.LayerNorm(subspace_dim, eps=eps),
        )
        self.change_norm = nn.LayerNorm(subspace_dim, eps=eps)

        self.fusion = AdaptiveViewFusion(
            subspace_dim=subspace_dim, num_heads=num_heads, dropout=dropout, eps=eps
        )

    def forward(
        self,
        context_query: torch.Tensor,
        visual_cand: torch.Tensor,
        visual_ref: torch.Tensor,
        dynamics_cand: torch.Tensor,
        dynamics_ref: torch.Tensor,
        raw_novelty: torch.Tensor,
        return_diagnostics: bool = False,
    ):
        v_pair = torch.cat(
            (visual_cand, visual_ref, visual_cand - visual_ref, visual_cand * visual_ref),
            dim=-1,
        )
        v_cues = torch.cat(
            (raw_novelty, _safe_rms_diff(visual_cand, visual_ref, self.eps)), dim=-1
        )
        appearance_contrast = self.visual_norm(
            self.visual_dir(v_pair) + self.visual_mag(v_cues)
        )

        p_pair = torch.cat(
            (dynamics_cand, dynamics_ref, dynamics_cand - dynamics_ref, dynamics_cand * dynamics_ref),
            dim=-1,
        )
        p_cues = torch.cat(
            (
                _safe_rms_diff(dynamics_cand, dynamics_ref, self.eps),
                _safe_rms_norm(dynamics_cand, self.eps) - _safe_rms_norm(dynamics_ref, self.eps),
            ),
            dim=-1,
        )
        dynamics_contrast = self.change_norm(
            self.change_dir(p_pair) + self.change_mag(p_cues)
        )

        if return_diagnostics:
            state, gates = self.fusion(context_query, appearance_contrast, dynamics_contrast, True)
            with torch.no_grad():
                stats = {
                    "appearance_gate_mean": gates[..., 0].mean(),
                    "dynamics_gate_mean": gates[..., 1].mean(),
                    "secm_state_rms": state.square().mean().sqrt(),
                }
            return state, stats
        return self.fusion(context_query, appearance_contrast, dynamics_contrast)


class SelfExcludedContrastModule(nn.Module):
    """Self-Excluded Contrast Module (SECM) operating on unsmoothed input frames X."""

    def __init__(
        self,
        raw_dim: int = 1024,
        subspace_dim: int = 32,
        num_heads: int = 4,
        dropout: float = 0.2,
        raw_dropout: float = 0.5,
        exclude_radius: int = 8,
        eps: float = 1e-6,
    ):
        super().__init__()
        if subspace_dim < 8 or subspace_dim % 4 != 0 or raw_dim < 1:
            raise ValueError("subspace_dim must be >= 8 and divisible by 4.")
        self.raw_dim = int(raw_dim)
        self.subspace_dim = int(subspace_dim)
        self.eps = float(eps)
        self.input_scale = math.sqrt(float(raw_dim))

        self.raw_drop = SequenceChannelDropout(p=raw_dropout)
        self.appearance_proj = nn.Sequential(
            nn.Linear(raw_dim, subspace_dim, bias=False),
            nn.LayerNorm(subspace_dim, eps=eps),
        )
        nn.init.orthogonal_(self.appearance_proj[0].weight)

        self.dynamics_encoder = LocalDynamicsEncoder(
            raw_dim=raw_dim, subspace_dim=subspace_dim, eps=eps
        )
        self.ref_attention = SelfExcludedReferenceAttention(
            subspace_dim=subspace_dim, exclude_radius=exclude_radius, eps=eps
        )
        self.dual_contrast = DualViewContrast(
            subspace_dim=subspace_dim, num_heads=num_heads, dropout=dropout, eps=eps
        )

    def _raw_geometric_cues(self, unit_raw: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        if unit_raw.shape[0] == 1:
            return unit_raw.new_zeros((1, 2))
        raw_ref = weights @ unit_raw
        l2_dist = _safe_l2_norm(unit_raw - raw_ref, self.eps)
        ref_unit = F.normalize(raw_ref, dim=-1, eps=self.eps)
        cos_dist = 1.0 - (unit_raw * ref_unit).sum(dim=-1, keepdim=True)
        return torch.cat((l2_dist, cos_dist), dim=-1)

    def forward(
        self,
        context_queries: torch.Tensor,
        raw_frames: torch.Tensor,
        return_diagnostics: bool = False,
    ):
        if raw_frames.ndim != 2 or raw_frames.shape[1] != self.raw_dim or raw_frames.shape[0] < 1:
            raise ValueError(f"Expected nonempty [T, {self.raw_dim}] raw frame features.")
        if context_queries.shape[0] != raw_frames.shape[0]:
            raise ValueError("context_queries and raw_frames must share frame count T.")

        raw_reg = self.raw_drop(raw_frames)
        unit_raw = F.normalize(raw_reg, dim=-1, eps=self.eps)
        centered = unit_raw - unit_raw.mean(0, keepdim=True)
        centered_unit = centered / (centered.square().sum(dim=-1, keepdim=True) + self.eps * self.eps).sqrt()

        appearance = self.appearance_proj(centered_unit * self.input_scale)
        dynamics = self.dynamics_encoder(unit_raw)
        affinity = self.ref_attention.affinity(appearance)
        raw_cues = self._raw_geometric_cues(unit_raw, affinity)

        if return_diagnostics:
            _, v_cand, v_ref, p_cand, p_ref, ref_stats = self.ref_attention(
                appearance, dynamics, True, affinity=affinity
            )
            state, con_stats = self.dual_contrast(
                context_queries, v_cand, v_ref, p_cand, p_ref, raw_cues, True
            )
            stats = {}
            stats.update(con_stats)
            stats.update(ref_stats)
            return state, {k: v.detach() for k, v in stats.items()}

        _, v_cand, v_ref, p_cand, p_ref = self.ref_attention(
            appearance, dynamics, affinity=affinity
        )
        return self.dual_contrast(context_queries, v_cand, v_ref, p_cand, p_ref, raw_cues)
