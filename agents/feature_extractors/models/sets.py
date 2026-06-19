from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from utils.string2flax import string2flax

from ..core import AbstractFEConfig, BaseFeatureExtractor
from ..layers.common import FourierFeatureNetwork

# --- DeepSet Feature Extractor ---


@dataclass
class DeepSetFEConfig(AbstractFEConfig):
    input_height: int = 96
    input_width: int = 64
    input_delta_t: float = 0.1
    item_encoder_units: tuple[int, ...] = (128, 128)
    set_encoder_units: tuple[int, ...] = (128, 128)
    ffn_b_temporal_scale: float = 5.0
    ffn_b_spatial_scale: float = 40.0
    aggregation_type: str = "temporal_gating"
    ignore_polarity: bool = True
    kernel_init: str = "lecun_normal"
    dtype: str = "float32"

    def build_ctor(self) -> Callable[[], nn.Module]:
        config_dict = self.__dict__
        if isinstance(self.kernel_init, str):
            config_dict["kernel_init"] = string2flax(self.kernel_init)
        if isinstance(self.dtype, str):
            config_dict["dtype"] = string2flax(self.dtype)

        return partial(DeepSetFeatureExtractor, **config_dict)


class DeepSetFeatureExtractor(BaseFeatureExtractor):
    input_height: int = 96
    input_width: int = 64
    input_delta_t: float = 0.1
    item_encoder_units: Tuple[int] = (128, 128)
    set_encoder_units: Tuple[int] = (128, 128)
    ffn_b_temporal_scale: float = 5.0
    ffn_b_spatial_scale: float = 40.0
    aggregation_type: str = "temporal_gating"
    ignore_polarity: bool = True
    kernel_init: Callable = nn.initializers.lecun_normal()
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, **kwargs):
        # x: (Seq_Len, Batch, Max_events, 4) or (Batch, Max_events, 4) - [Timestamp, X, Y, Polarity]

        if x.dtype != self.dtype:
            x = x.astype(self.dtype)
        assert (
            x.shape[-1] == 4
        ), "The last dimension of x must be 4, representing [Timestamp, X, Y, Polarity]"
        t_raw = x[..., 0]
        x_raw = x[..., 1]
        y_raw = x[..., 2]
        p_raw = x[..., 3]

        # Calculate padding mask (padding is indicated by -1 in timestamp)
        padding_mask = jnp.where(
            t_raw >= 0, True, False
        )  # (Seq_Len, Batch, Max_events) or (Batch, Max_event

        t_rel = (x[..., 0:1]) / self.input_delta_t * 2 - 1.0
        t_rel = jnp.clip(t_rel, -1.0, 1.0)
        t_rel = jnp.where(padding_mask[..., None], t_rel, 0.0)

        max_dim = max(self.input_width, self.input_height)
        xc = x_raw + 0.5 - self.input_width / 2  # Centered X (pixels)
        yc = y_raw + 0.5 - self.input_height / 2  # Centered Y (pixels)
        # Normalize by half the max dimension to map the longest side roughly to [-1, 1]
        scale_factor = max_dim / 2.0
        x_norm = xc / scale_factor
        y_norm = yc / scale_factor


        x_t = FourierFeatureNetwork(
            features=self.item_encoder_units[0],
            b_scale=self.ffn_b_temporal_scale,
            dtype=self.dtype,
        )(t_rel)

        s_norm = jnp.stack([x_norm, y_norm], axis=-1)

        x_s = FourierFeatureNetwork(
            features=self.item_encoder_units[0],
            b_scale=self.ffn_b_spatial_scale,
            dtype=self.dtype,
        )(s_norm)

        if not self.ignore_polarity:
            x_p = nn.Embed(
                num_embeddings=2, features=self.item_encoder_units[0], dtype=self.dtype
            )(p_raw)
        else:
            x_p = 0.0

        if self.aggregation_type == "sum":
            x = x_s + x_t + x_p
        elif self.aggregation_type == "concat":
            if not self.ignore_polarity:
                x = jnp.concatenate(
                    [x_s, x_t, x_p],
                    axis=-1,
                )
            else:
                x = jnp.concatenate(
                    [x_s, x_t],
                    axis=-1,
                )
        elif self.aggregation_type == "temporal_gating":
            x_t = nn.Dense(
                self.item_encoder_units[0],
                kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)),
                bias_init=nn.initializers.constant(0.0),
                dtype=self.dtype,
                name="aggregation_proj",
            )(x_t)
            gate = nn.sigmoid(x_t)
            x = x_s * gate + x_p
        else:
            raise ValueError(
                f"Unknown aggregation_type: {self.aggregation_type}. Must be 'sum', 'mult' or 'concat'."
            )

        for f in self.item_encoder_units[1:]:
            x = nn.Dense(features=f, kernel_init=self.kernel_init, dtype=self.dtype)(x)
            x = nn.relu(x)

        x = jnp.where(padding_mask[..., None], x, 0.0)
        x = jnp.sum(x, axis=-2)

        # Set transforms
        for f in self.set_encoder_units:
            x = nn.Dense(features=f, kernel_init=self.kernel_init, dtype=self.dtype)(x)
            x = nn.relu(x)

        return x
