"""ProSEC: Prototype-Guided Self-Excluded Contrast Network for Video Summarization."""
from .bpcm import BalancedPrototypeContextModule
from .secm import (
    AdaptiveViewFusion,
    DualViewContrast,
    LocalDynamicsEncoder,
    SelfExcludedContrastModule,
    SelfExcludedReferenceAttention,
    SequenceChannelDropout,
)
from .model import ProSEC, build_prosec

__all__ = [
    "ProSEC",
    "build_prosec",
    "BalancedPrototypeContextModule",
    "SelfExcludedContrastModule",
    "SelfExcludedReferenceAttention",
    "LocalDynamicsEncoder",
    "AdaptiveViewFusion",
    "DualViewContrast",
    "SequenceChannelDropout",
]
