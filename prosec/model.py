"""ProSEC: Prototype-Guided Self-Excluded Contrast Network for Video Summarization."""
from typing import Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import GoogLeNet_Weights

from .backbone import SpatiotemporalEncoder
from .bpcm import BalancedPrototypeContextModule
from .secm import SelfExcludedContrastModule


def soft_standardize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Variance-bounded standardization operator Phi(u) = (u - mu) / sqrt(Var + 1)."""
    centered = x - x.mean(dim=dim, keepdim=True)
    return centered / (centered.square().mean(dim=dim, keepdim=True) + 1.0).sqrt()


class ProSEC(nn.Module):
    """Prototype-Guided Self-Excluded Contrast Network for Video Summarization."""

    def __init__(
        self,
        input_dim: int = 1024,
        backbone_dim: int = 1024,
        num_prototypes: int = 4,
        kmeans_iters: int = 3,
        subspace_dim: int = 32,
        num_heads: int = 4,
        module_dropout: float = 0.2,
        raw_dropout: float = 0.5,
        exclude_radius: int = 8,
        eps: float = 1e-6,
        backbone_dropout_on: bool = True,
        backbone_dropout_ratio: float = 0.6,
        head_dropout: Optional[float] = None,
    ):
        super().__init__()
        if subspace_dim < 8 or subspace_dim % 4 != 0 or num_heads < 1 or subspace_dim % num_heads != 0:
            raise ValueError("subspace_dim must be >= 8 and divisible by 4 and num_heads.")

        self.input_dim = int(input_dim)
        self.backbone_dim = int(backbone_dim)
        self.eps = float(eps)

        self.encoder = SpatiotemporalEncoder(
            dim=self.backbone_dim,
            dropout_on=backbone_dropout_on,
            dropout_ratio=backbone_dropout_ratio,
            cls_on=True,
        )

        # Base importance scoring head f_base(.)
        if head_dropout is None:
            self.base_head = nn.Sequential(
                nn.Linear(self.backbone_dim, self.backbone_dim),
                nn.ReLU(),
                nn.Dropout(p=0.5),
                nn.LayerNorm(self.backbone_dim, eps=1e-6),
            )
        else:
            self.base_head = nn.Sequential(
                nn.Linear(self.backbone_dim, self.backbone_dim),
                nn.ReLU(),
                nn.LayerNorm(self.backbone_dim, eps=1e-6),
                nn.Dropout(p=float(head_dropout)),
            )
        self.base_scorer = nn.Sequential(
            nn.Linear(self.backbone_dim, 1),
            nn.Sigmoid(),
        )
        nn.init.xavier_uniform_(self.base_head[0].weight, gain=np.sqrt(2.0))
        nn.init.constant_(self.base_head[0].bias, 0.1)
        nn.init.xavier_uniform_(self.base_scorer[0].weight, gain=np.sqrt(2.0))
        nn.init.constant_(self.base_scorer[0].bias, 0.1)

        with torch.random.fork_rng(devices=[]):
            if self.input_dim != self.backbone_dim:
                self.input_proj = nn.Linear(self.input_dim, self.backbone_dim, bias=False)
                nn.init.orthogonal_(self.input_proj.weight)
            else:
                self.input_proj = None

            self.ctx_proj = nn.Sequential(
                nn.LayerNorm(self.backbone_dim, eps=eps),
                nn.Linear(self.backbone_dim, subspace_dim),
                nn.LayerNorm(subspace_dim, eps=eps),
            )
            self.bpcm = BalancedPrototypeContextModule(
                subspace_dim=subspace_dim,
                num_prototypes=num_prototypes,
                kmeans_iters=kmeans_iters,
                num_heads=num_heads,
                dropout=module_dropout,
                eps=eps,
            )
            self.secm = SelfExcludedContrastModule(
                raw_dim=self.input_dim,
                subspace_dim=subspace_dim,
                num_heads=num_heads,
                dropout=module_dropout,
                raw_dropout=raw_dropout,
                exclude_radius=exclude_radius,
                eps=eps,
            )

            # Dual-level gated fusion
            self.bpcm_mod = nn.Linear(subspace_dim, self.backbone_dim, bias=False)
            nn.init.zeros_(self.bpcm_mod.weight)
            self.bpcm_gate_logit = nn.Parameter(torch.zeros(1))

            self.contrast_head = nn.Sequential(
                nn.Linear(subspace_dim, subspace_dim),
                nn.GELU(),
                nn.Dropout(float(module_dropout)),
                nn.LayerNorm(subspace_dim, eps=eps),
                nn.Linear(subspace_dim, 1),
            )
            self.contrast_gate_logit = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
        return_logits: bool = False,
    ):
        """Forward pass on stacked [1, 3, T, D_in] frame features."""
        if x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 3 or x.shape[2] < 1 or x.shape[3] != self.input_dim:
            raise ValueError(f"Expected [1, 3, T, {self.input_dim}] input features, got {tuple(x.shape)}.")

        raw_frames = x[0, 0]
        orig_t = raw_frames.shape[0]

        if self.input_proj is not None:
            ln_in = F.layer_norm(raw_frames, (self.input_dim,), eps=self.eps)
            adapted = self.input_proj(ln_in)
            x_bb = adapted.unsqueeze(0).unsqueeze(0).expand(1, 3, orig_t, self.backbone_dim)
        else:
            x_bb = x

        min_t = 15 - int(self.encoder.cls_on)
        if orig_t < min_t:
            pad_n = min_t - orig_t
            x_bb = torch.cat((x_bb, x_bb[:, :, -1:, :].expand(1, 3, pad_n, self.backbone_dim)), dim=2)

        encoded = self.encoder(x_bb)[:orig_t]
        enc_rms = encoded.detach().square().mean().clamp_min(self.eps ** 2).sqrt()
        encoded_cal = (encoded / enc_rms).detach() + (encoded - encoded.detach())

        ctx_desc = self.ctx_proj(encoded_cal)
        if return_diagnostics:
            context_queries, delta_u, bpcm_stats = self.bpcm(ctx_desc, return_diagnostics=True)
            contrast_state, secm_stats = self.secm(context_queries, raw_frames, return_diagnostics=True)
        else:
            context_queries, delta_u = self.bpcm(ctx_desc, return_diagnostics=False)
            contrast_state = self.secm(context_queries, raw_frames, return_diagnostics=False)

        bpcm_dir = torch.tanh(soft_standardize(self.bpcm_mod(delta_u), dim=-1))
        bpcm_gate = torch.sigmoid(self.bpcm_gate_logit)
        bpcm_gain = 1.0 + bpcm_gate * bpcm_dir
        encoded_mod = encoded * bpcm_gain

        base_hidden = self.base_head(encoded_mod)
        base_logits = self.base_scorer[0](base_hidden).squeeze(-1)

        contrast_raw = self.contrast_head(contrast_state).squeeze(-1)
        contrast_gate = torch.sigmoid(self.contrast_gate_logit)
        contrast_delta = contrast_gate * soft_standardize(contrast_raw, dim=0)
        logits = base_logits + contrast_delta
        scores = torch.sigmoid(logits)

        if return_diagnostics:
            with torch.no_grad():
                diagnostics = {}
                diagnostics.update(bpcm_stats)
                diagnostics.update(secm_stats)
                diagnostics["bpcm_gate"] = bpcm_gate.detach().squeeze()
                diagnostics["contrast_gate"] = contrast_gate.detach().squeeze()
                diagnostics["base_logit_std"] = base_logits.std(unbiased=False).detach()
                diagnostics["contrast_delta_rms"] = contrast_delta.square().mean().sqrt().detach()
                diagnostics["sigmoid_derivative_mean"] = (scores * (1.0 - scores)).mean().detach()
            return scores, diagnostics

        return logits if return_logits else scores


def build_prosec(pretrained_backbone: bool = True, **kwargs) -> ProSEC:
    """Construct ProSEC and optionally initialize GoogLeNet weights from ImageNet-1K."""
    model = ProSEC(**kwargs)
    if pretrained_backbone:
        state = GoogLeNet_Weights.IMAGENET1K_V1.get_state_dict(progress=False)
        target = model.encoder.googlenet.state_dict()
        for name, value in state.items():
            if not name.startswith("aux") and name in target:
                target[name] = value
        model.encoder.googlenet.load_state_dict(target)
    return model
