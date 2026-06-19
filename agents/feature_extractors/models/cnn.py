from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from utils.string2flax import string2flax

from ..core import AbstractFEConfig, BaseFeatureExtractor

# --- Nature CNN ---


@dataclass
class NatureCNNFEConfig(AbstractFEConfig):
    conv_arch: Tuple[Tuple[int, int, int], ...] = ((32, 8, 4), (64, 4, 2), (64, 3, 1))
    output_dim: int = 512
    normalization_type: str = "default"  # "default", "log1p", "none"
    use_bias: bool = False
    kernel_init: str = "lecun_normal"
    activation: str = "relu"
    force_downscale: bool = False
    forced_res: Tuple[int, int] = (96, 96)
    dtype: str = "float32"

    def build_ctor(self) -> Callable[[], nn.Module]:
        config_dict = self.__dict__
        if isinstance(self.kernel_init, str):
            config_dict["kernel_init"] = string2flax(self.kernel_init)
        if isinstance(self.activation, str):
            config_dict["activation"] = string2flax(self.activation)
        if isinstance(self.dtype, str):
            config_dict["dtype"] = string2flax(self.dtype)
        return partial(NatureCNN, **config_dict)


class NatureCNN(BaseFeatureExtractor):
    conv_arch: Tuple[Tuple[int, int, int], ...] = ((32, 8, 4), (64, 4, 2), (64, 3, 1))
    output_dim: int = 512
    normalization_type: str = "default"  # "default", "log1p", "none"
    use_bias: bool = False
    kernel_init: Callable = nn.initializers.lecun_normal()
    activation: Callable = nn.relu
    force_downscale: bool = False
    forced_res: Tuple[int, int] = (96, 96)
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, **kwargs):
        # x: (B, H, W, C)
        if x.dtype != self.dtype:
            x = x.astype(self.dtype)

        if not isinstance(x, jnp.ndarray):
            x = jnp.array(x)

        if self.force_downscale:
            forced_h, forced_w = self.forced_res
            x = jax.image.resize(
                x, (*x.shape[:-3], forced_h, forced_w, x.shape[-1]), method="bilinear"
            )

        if self.normalization_type == "default":
            x = x / 255.0  # normalize pixel values
        elif self.normalization_type == "log1p":
            x = jnp.log1p(x)

        for features, kernel_size, strides in self.conv_arch:
            x = nn.Conv(
                features=features,
                kernel_size=(kernel_size, kernel_size),
                strides=(strides, strides),
                use_bias=self.use_bias,
                dtype=self.dtype,
                kernel_init=self.kernel_init,
            )(x)
            x = self.activation(x)

        leading_dims = x.shape[:-3]
        x = x.reshape((*leading_dims, -1))  # flatten
        x = nn.Dense(
            features=self.output_dim, kernel_init=self.kernel_init, dtype=self.dtype
        )(x)
        x = self.activation(x)
        return x


# --- Impala CNN ---


@dataclass
class ImpalaCNNFEConfig(AbstractFEConfig):
    conv_arch: Tuple[Tuple[int, int, int, int], ...] = (
        (16, 3, 1, 2),  # features, kernel_size, strides, res_blocks
        (32, 3, 1, 2),
        (32, 3, 1, 2),
    )
    output_dim: int = 256
    normalization_type: str = "default"  # "default", "log1p", "none"
    use_bias: bool = False
    kernel_init: str = "lecun_normal"
    activation: str = "relu"
    force_downscale: bool = False
    forced_res: Tuple[int, int] = (96, 96)
    dtype: str = "float32"

    def build_ctor(self) -> Callable[[], nn.Module]:
        config_dict = self.__dict__
        if isinstance(self.kernel_init, str):
            config_dict["kernel_init"] = string2flax(self.kernel_init)

        if isinstance(self.activation, str):
            config_dict["activation"] = string2flax(self.activation)
        if isinstance(self.dtype, str):
            config_dict["dtype"] = string2flax(self.dtype)

        return partial(ImpalaCNN, **config_dict)


class ImpalaCNNBlock(nn.Module):
    conv_arch: Tuple[int, int, int, int]
    use_bias: bool = False
    kernel_init: Callable = nn.initializers.lecun_normal()
    activation: Callable = nn.relu
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        features, kernel_size, strides, res_blocks = self.conv_arch

        x = nn.Conv(
            features=features,
            kernel_size=(kernel_size, kernel_size),
            strides=(strides, strides),
            use_bias=self.use_bias,
            dtype=self.dtype,
            kernel_init=self.kernel_init,
        )(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding="SAME")
        for _ in range(res_blocks):
            skip = x
            x = self.activation(x)
            x = nn.Conv(
                features=features,
                kernel_size=(kernel_size, kernel_size),
                strides=(strides, strides),
                padding="SAME",
                use_bias=self.use_bias,
                dtype=self.dtype,
                kernel_init=self.kernel_init,
            )(x)
            x = self.activation(x)
            x = nn.Conv(
                features=features,
                kernel_size=(kernel_size, kernel_size),
                strides=(strides, strides),
                padding="SAME",
                use_bias=self.use_bias,
                dtype=self.dtype,
                kernel_init=self.kernel_init,
            )(x)
            x = x + skip
        return x


class ImpalaCNN(BaseFeatureExtractor):
    # https://arxiv.org/pdf/1802.01561
    conv_arch: Tuple[Tuple[int, int, int, int], ...] = (
        (16, 3, 1, 2),
        (32, 3, 1, 2),
        (32, 3, 1, 2),
    )
    output_dim: int = 256
    normalization_type: str = "default"
    use_bias: bool = False
    kernel_init: Callable = nn.initializers.lecun_normal()
    activation: Callable = nn.relu
    force_downscale: bool = False
    forced_res: Tuple[int, int] = (96, 96)
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, **kwargs):
        if x.dtype != self.dtype:
            x = x.astype(self.dtype)

        if not isinstance(x, jnp.ndarray):
            x = jnp.array(x)

        if self.force_downscale:
            forced_h, forced_w = self.forced_res
            x = jax.image.resize(
                x, (*x.shape[:-3], forced_h, forced_w, x.shape[-1]), method="bilinear"
            )

        if self.normalization_type == "default":
            x = x / 255.0
        elif self.normalization_type == "log1p":
            x = jnp.log1p(x)

        for block_arch in self.conv_arch:
            x = ImpalaCNNBlock(
                conv_arch=block_arch,
                use_bias=self.use_bias,
                kernel_init=self.kernel_init,
                activation=self.activation,
                dtype=self.dtype,
            )(x)

        leading_dims = x.shape[:-3]
        x = x.reshape((*leading_dims, -1))
        x = nn.Dense(
            features=self.output_dim, kernel_init=self.kernel_init, dtype=self.dtype
        )(x)
        x = self.activation(x)
        return x


# --- DMR CNN ---
@dataclass
class DMRCNNFEConfig(AbstractFEConfig):
    conv_arch: Tuple[Tuple[int, int, int], ...] = (
        (64, 5, 2),
        (128, 3, 2),
        (256, 3, 2),
        (256, 3, 2),
    )
    output_dim: int = 3072  # 256 * 12
    normalization_type: str = "default"  # "default", "log1p", "none"
    use_bias: bool = False
    kernel_init: str = "lecun_normal"
    activation: str = "relu"
    dtype: str = "float32"

    def build_ctor(self) -> Callable[[], nn.Module]:
        config_dict = self.__dict__
        if isinstance(self.kernel_init, str):
            config_dict["kernel_init"] = string2flax(self.kernel_init)
        if isinstance(self.activation, str):
            config_dict["activation"] = string2flax(self.activation)
        if isinstance(self.dtype, str):
            config_dict["dtype"] = string2flax(self.dtype)
        return partial(NatureCNN, **config_dict)


class DMRCNN(BaseFeatureExtractor):
    # https://openaccess.thecvf.com/content/CVPR2024/papers/Xu_DMR_Decomposed_Multi-Modality_Representations_for_Frames_and_Events_Fusion_in_CVPR_2024_paper.pdf
    conv_arch: Tuple[Tuple[int, int, int], ...] = (
        (64, 5, 2),
        (128, 3, 2),
        (256, 3, 2),
        (256, 3, 2),
    )
    output_dim: int = 3072  # 256 * 12
    normalization_type: str = "default"  # "default", "log1p", "none"
    use_bias: bool = False
    kernel_init: Callable = nn.initializers.lecun_normal()
    activation: Callable = nn.relu
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, **kwargs):
        # x: (B, H, W, C)
        if x.dtype != self.dtype:
            x = x.astype(self.dtype)

        if not isinstance(x, jnp.ndarray):
            x = jnp.array(x)

        if self.normalization_type == "default":
            x = x / 255.0  # normalize pixel values
        elif self.normalization_type == "log1p":
            x = jnp.log1p(x)

        for features, kernel_size, strides in self.conv_arch:
            x = nn.Conv(
                features=features,
                kernel_size=(kernel_size, kernel_size),
                strides=(strides, strides),
                use_bias=self.use_bias,
                padding="VALID",
                dtype=self.dtype,
                kernel_init=self.kernel_init,
            )(x)
            x = self.activation(x)

        leading_dims = x.shape[:-3]
        x = x.reshape((*leading_dims, -1))  # flatten
        x = nn.Dense(
            features=self.output_dim, kernel_init=self.kernel_init, dtype=self.dtype
        )(x)
        x = nn.LayerNorm(dtype=self.dtype)(x)
        return x