from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import flax.linen as nn
import jax.numpy as jnp

from utils.string2flax import string2flax

from ..core import AbstractFEConfig, BaseFeatureExtractor


class BaseFeatureExtractor(nn.Module):
    @nn.compact
    def __call__(self, x, **kwargs):
        raise NotImplementedError

    def get_aux_loss(self, x, **kwargs):
        return 0.0


@dataclass
class PassThroughFEConfig(AbstractFEConfig):
    def build_ctor(self) -> Callable[[], nn.Module]:
        return PassThroughExtractor  # already a zero-arg constructor


class PassThroughExtractor(BaseFeatureExtractor):
    @nn.compact
    def __call__(self, x, **kwargs):
        return x


@dataclass
class DeadEndFEConfig(AbstractFEConfig):
    def build_ctor(self) -> Callable[[], nn.Module]:
        return DeadEndExtractor  # already a zero-arg constructor


class DeadEndExtractor(BaseFeatureExtractor):
    @nn.compact
    def __call__(self, x, **kwargs):
        # return jnp.zeros((x.shape[0], 1))
        return jnp.zeros((x.shape[0], 0))


@dataclass
class FlatFEConfig(AbstractFEConfig):
    n_hidden: int = 128
    dtype: str = "float32"

    def build_ctor(self) -> Callable[[], nn.Module]:
        config_dict = self.__dict__
        if isinstance(self.dtype, str):
            config_dict["dtype"] = string2flax(self.dtype)
        return partial(FlatFeatureExtractor, **config_dict)


class FlatFeatureExtractor(BaseFeatureExtractor):
    n_hidden: int = 128
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, **kwargs):
        return nn.relu(nn.Dense(features=self.n_hidden, dtype=self.dtype)(x))