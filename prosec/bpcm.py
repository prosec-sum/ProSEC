"""Balanced Prototype Context Module (BPCM).

Groups frame-level spatiotemporal features onto the unit hypersphere via
spherical k-means, combines uniform inter-prototype reasoning with cluster-
duration encoding, and broadcasts prototype context updates back to frames.
"""
import torch
from torch import nn
import torch.nn.functional as F


class BalancedPrototypeContextModule(nn.Module):
    """Duration-balanced global scene context modeling via semantic prototypes."""

    def __init__(
        self,
        subspace_dim: int = 32,
        num_prototypes: int = 4,
        kmeans_iters: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
        eps: float = 1e-6,
    ):
        super().__init__()
        if (
            subspace_dim < 4
            or num_prototypes < 1
            or kmeans_iters < 0
            or num_heads < 1
            or subspace_dim % num_heads != 0
        ):
            raise ValueError("Invalid BPCM dimensions or clustering parameters.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("BPCM dropout must be in [0, 1).")

        self.subspace_dim = int(subspace_dim)
        self.num_prototypes = int(num_prototypes)
        self.kmeans_iters = int(kmeans_iters)
        self.eps = float(eps)

        self.occupancy = nn.Linear(1, self.subspace_dim, bias=False)
        self.prototype_norm = nn.LayerNorm(self.subspace_dim, eps=eps)
        self.attention = nn.MultiheadAttention(
            self.subspace_dim, num_heads, dropout=float(dropout), batch_first=True
        )
        self.norm_attn = nn.LayerNorm(self.subspace_dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(2 * self.subspace_dim, 2 * self.subspace_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(2 * self.subspace_dim, self.subspace_dim),
        )
        self.norm_ffn = nn.LayerNorm(self.subspace_dim, eps=eps)

    @torch.no_grad()
    def _assign(self, features: torch.Tensor) -> torch.Tensor:
        """Deterministic farthest-first initialization + spherical k-means assignment."""
        centered = features.detach().float()
        centered = centered - centered.mean(0, keepdim=True)
        norm = (centered.square().sum(dim=-1, keepdim=True) + self.eps * self.eps).sqrt()
        unit_u = centered / norm
        frame_count = unit_u.shape[0]
        k_eff = min(self.num_prototypes, frame_count)
        if k_eff == 1:
            return torch.ones((frame_count, 1), dtype=features.dtype, device=features.device)

        sim = unit_u @ unit_u.T
        first_anchor = centered.square().sum(-1).argmin()
        selected = torch.zeros(frame_count, dtype=torch.bool, device=unit_u.device)
        selected.scatter_(0, first_anchor.unsqueeze(0), True)
        anchors = [first_anchor]
        max_sim = sim[first_anchor].clone()

        for _ in range(1, k_eff):
            idx = max_sim.masked_fill(selected, 2.0).argmin()
            anchors.append(idx)
            selected.scatter_(0, idx.unsqueeze(0), True)
            max_sim = torch.maximum(max_sim, sim[idx])

        centroids = unit_u[torch.stack(anchors)]
        for _ in range(self.kmeans_iters):
            labels = (unit_u @ centroids.T).argmax(dim=-1)
            assign = F.one_hot(labels, num_classes=k_eff).to(unit_u.dtype)
            sums = assign.T @ unit_u
            nonempty = assign.sum(0, keepdim=True).T > 0
            updated = sums / (sums.square().sum(dim=-1, keepdim=True) + self.eps * self.eps).sqrt()
            centroids = torch.where(nonempty, updated, centroids)

        labels = (unit_u @ centroids.T).argmax(dim=-1)
        return F.one_hot(labels, num_classes=k_eff).to(features.dtype)

    def forward(self, features: torch.Tensor, return_diagnostics: bool = False):
        """Return context queries Q = U + delta_U and prototype context updates delta_U."""
        if features.ndim != 2 or features.shape[1] != self.subspace_dim or features.shape[0] < 1:
            raise ValueError("Expected nonempty [T, subspace_dim] features.")

        assignment = self._assign(features)
        counts = assignment.sum(0)
        active = counts > 0
        active_f = active.to(features.dtype)
        n_active = active_f.sum().clamp_min(1.0)

        proto_raw = (assignment.T @ features) / counts.clamp_min(1.0)[:, None]
        fraction = counts / counts.sum().clamp_min(1.0)
        duration_cue = torch.log1p(n_active * fraction).unsqueeze(-1)
        proto = self.prototype_norm(proto_raw + self.occupancy(duration_cue))

        pad_mask = (~active).unsqueeze(0)
        message, attention = self.attention(
            proto.unsqueeze(0),
            proto.unsqueeze(0),
            proto.unsqueeze(0),
            key_padding_mask=pad_mask,
            need_weights=return_diagnostics,
            average_attn_weights=False,
        )
        proto_att = self.norm_attn(proto + message.squeeze(0))
        proto_mean = (
            (proto_att * active_f[:, None]).sum(0, keepdim=True) / n_active
        ).expand_as(proto_att)
        updated = self.norm_ffn(
            proto_att + self.ffn(torch.cat((proto_att, proto_att - proto_mean), dim=-1))
        )

        delta_g = (updated - proto) * active_f[:, None]
        delta_u = assignment @ delta_g
        queries = features + delta_u

        if not return_diagnostics:
            return queries, delta_u

        with torch.no_grad():
            ent_per_q = -(attention * attention.clamp_min(self.eps).log()).sum(-1)
            ent_active = (ent_per_q * active_f.view(1, 1, -1)).sum(-1) / n_active
            stats = {
                "bpcm_active_prototypes": n_active,
                "bpcm_isolated_fraction": ((counts <= 2.0) & active).to(features.dtype).sum() / n_active,
                "bpcm_occupancy_min": fraction.masked_fill(~active, 1.0).min(),
                "bpcm_occupancy_max": fraction.max(),
                "bpcm_attention_entropy": ent_active.mean(),
                "bpcm_update_rms": delta_u.square().mean().sqrt(),
            }
        return queries, delta_u, {k: v.detach() for k, v in stats.items()}
