import flax.linen as nn
import jax.numpy as jnp
from typing import Protocol, Callable, Any


class BaseFeatureExtractor(nn.Module):
    """
    Abstract base class for all Feature Extractors.
    """

    @nn.compact
    def __call__(self, x, **kwargs):
        raise NotImplementedError

    def get_aux_loss(self, x, **kwargs) -> float:
        """
        Calculate auxiliary loss for the feature extractor (e.g., reconstruction loss).
        Returns 0.0 by default.
        """
        return 0.0


class AbstractFEConfig(Protocol):
    """
    Protocol defining the interface for Feature Extractor configurations.
    """

    def build_ctor(self) -> Callable[[], nn.Module]:
        raise NotImplementedError
