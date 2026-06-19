from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional, Sequence, Union

import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from utils.string2flax import string2flax

from ..core import AbstractFEConfig, BaseFeatureExtractor
from ..layers.attention import (
    PerceiverCrossAttention,
    TransformerEncoderLayer,
)
from ..layers.embeddings import (
    FourierEncoder,
    LearnableGridEmbedding,
    RandomFourierEncoder,
)
from ..layers.pooling import GlobalAveragePooling

class MLPBlock(nn.Module):
    hidden_dim: int
    dtype = jnp.float32

    @nn.compact
    def __call__(self, x, **kwargs):
        x = nn.Dense(
            self.hidden_dim * 2,
            kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)),
            bias_init=nn.initializers.zeros_init(),
            dtype=self.dtype,
        )(x)
        x = nn.gelu(x)
        x = nn.Dense(
            self.hidden_dim * 2,
            kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)),
            bias_init=nn.initializers.zeros_init(),
            dtype=self.dtype,
        )(x)
        x = nn.gelu(x)
        x = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.orthogonal(1.0),
            bias_init=nn.initializers.zeros_init(),
            dtype=self.dtype,
        )(x)
        return x


class FeatureEncoderBlock(nn.Module):
    embed_type: str
    hidden_dim: int
    prefix: Optional[str] = None
    rff_scale: Optional[Union[float, Sequence[float]]] = 10.0
    pe_wavelength: Optional[float] = 1.0
    max_value_dim0: Optional[float] = 100.0
    max_value_dim1: Optional[float] = 100.0
    dtype: Any = jnp.float32

    def setup(self):
        if self.embed_type == "rff":
            self.encoder = RandomFourierEncoder(
                output_dim=self.hidden_dim,
                scale=self.rff_scale,
                dtype=self.dtype,
                name=self.prefix + "_rff",
            )
        elif self.embed_type == "fourier":
            self.encoder = FourierEncoder(
                output_dim=self.hidden_dim,
                max_wavelength=self.pe_wavelength,
                dtype=self.dtype,
                name=self.prefix + "_fourier",
            )
        elif self.embed_type == "embed":
            self.encoder = LearnableGridEmbedding(
                hidden_dim=self.hidden_dim,
                max_h=self.max_value_dim0,
                max_w=self.max_value_dim1,
                dtype=self.dtype,
                name=self.prefix + "_learned_embed",
            )
        elif self.embed_type == "linear":
            self.encoder = nn.Dense(
                self.hidden_dim,
                dtype=self.dtype,
                name=self.prefix + "_linear",
            )

    def __call__(self, x):
        return self.encoder(x)


@dataclass
class FLEETFEConfig(AbstractFEConfig):
    input_height: int = 96
    input_width: int = 64
    input_delta_t: float = 0.1
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 1
    coord_embed: str = "rff"  # "embed", "rff", "fourier", "linear"
    temp_embed: str = "rff"
    rff_time_scale: float = 5.0
    rff_space_scale: float = 20.0
    pe_wavelength: float = 1.0
    num_latents: int = 32
    num_cross_attn_layers: int = 1
    ignore_temporal: bool = False
    ignore_spatial: bool = False
    ignore_polarity: bool = True
    aggregation_type: str = "temporal_gating"
    backbone_type: str = "mlp"
    sow_attn_weights: bool = False
    dtype: str = "float32"

    def build_ctor(self) -> Callable[[], nn.Module]:
        config_dict = self.__dict__
        if isinstance(self.dtype, str):
            config_dict["dtype"] = string2flax(self.dtype)

        return partial(FLEET, **config_dict)


class FLEET(BaseFeatureExtractor):
    input_height: int = 96
    input_width: int = 64
    input_delta_t: float = 0.1  # Delta_t of the input event sequence
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    coord_embed: str = "rff"   # "embed", "rff", "fourier", "linear"
    temp_embed: str = "rff"
    rff_time_scale: float = 5.0
    rff_space_scale: float = 20.0
    pe_wavelength: float = 1.0
    std: float = np.sqrt(2.0)
    num_latents: int = 32
    num_cross_attn_layers: int = 1
    ignore_temporal: bool = False
    ignore_spatial: bool = False
    ignore_polarity: bool = True
    aggregation_type: str = "temporal_gating"
    backbone_type: str = "mlp"
    sow_attn_weights: bool = False
    dtype: Any = jnp.float32

    def setup(self):
        # Temporal embedding
        if not self.ignore_temporal:
            self.time_enc = FeatureEncoderBlock(
                embed_type=self.temp_embed,
                hidden_dim=self.hidden_dim,
                prefix="time",
                rff_scale=self.rff_time_scale,
                pe_wavelength=self.pe_wavelength,
                max_value_dim0=self.input_delta_t,
                dtype=self.dtype,
            )

        # Spatial embedding
        if not self.ignore_spatial:
            self.space_enc = FeatureEncoderBlock(
                embed_type=self.coord_embed,
                hidden_dim=self.hidden_dim,
                prefix="space",
                rff_scale=self.rff_space_scale,
                pe_wavelength=self.pe_wavelength,
                max_value_dim0=self.input_height,
                max_value_dim1=self.input_width,
                dtype=self.dtype,
            )

        # Polarity embedding
        if not self.ignore_polarity:
            self.pol_enc = nn.Embed(
                num_embeddings=2, features=self.hidden_dim, dtype=self.dtype
            )

        # Embedding Aggregation approach
        if self.aggregation_type in [
            "concat",
            "temporal_gating",
        ]:
            # Init to gate half open
            self.aggregation_proj = nn.Dense(
                self.hidden_dim,
                kernel_init=nn.initializers.orthogonal(0.01),
                bias_init=nn.initializers.constant(0.0),
                dtype=self.dtype,
                name="aggregation_proj",
            )

        self.perceiver = PerceiverCrossAttention(
            hidden_dim=self.hidden_dim,
            num_latents=self.num_latents,
            num_cross_attention_heads=self.num_heads,
            num_cross_attn_layers=self.num_cross_attn_layers,
            sow_attn_weights=self.sow_attn_weights,
            dtype=self.dtype,
        )

        # Backbones operate on the K latents
        if self.backbone_type == "transformer":
            self.backbone = [
                TransformerEncoderLayer(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    init_std=self.std,
                    dtype=self.dtype,
                )
                for _ in range(self.num_layers)
            ]
        elif self.backbone_type == "mlp":
            self.backbone = [
                MLPBlock(hidden_dim=self.hidden_dim) for _ in range(self.num_layers)
            ]

        self.post_ln = nn.LayerNorm(dtype=self.dtype)

        # Pooling Strategy
        self.pooling = GlobalAveragePooling()

    def __call__(self, event_seq, **kwargs):
        """
        Args:
            event_seq: (Seq_Len, Batch, Max_events, 4) or (Batch, Max_events, 4) - [Timestamp, X, Y, Polarity]
            train: bool for dropout
        """
        if event_seq.dtype != self.dtype:
            event_seq = event_seq.astype(self.dtype)
        assert (
            event_seq.shape[-1] == 4
        ), "The last dimension of event_seq must be 4, representing [Timestamp, X, Y, Polarity]"
        t_raw = event_seq[..., 0]
        x_raw = event_seq[..., 1]
        y_raw = event_seq[..., 2]
        pol_raw = event_seq[..., 3]

        # Calculate padding mask (padding is indicated by -1 in timestamp)
        padding_mask = jnp.where(
            t_raw >= 0, True, False
        )  # (Seq_Len, Batch, Max_events) or (Batch, Max_events)

        if not self.ignore_temporal:
            # Temporal embedding
            t_rel = (event_seq[..., 0:1]) / self.input_delta_t * 2.0 - 1.0

            # Clamp to [-1, 1] to ensure stability even if events slightly exceed window
            t_rel = jnp.clip(t_rel, -1.0, 1.0)

            # Zero out padding in t_rel (avoids dirty data in padding affecting embeddings)
            t_rel = jnp.where(padding_mask[..., None], t_rel, 0.0)
            time_embedding = self.time_enc(t_rel)
        else:
            time_embedding = 0.0 if self.aggregation_type == "sum" else 1.0

        # Spatial Coord embedding
        if self.coord_embed in ["fourier", "rff"]:

            max_dim = max(self.input_width, self.input_height)

            if self.coord_embed == "fourier":
                # # Normalize x,y to [0,1]
                x_norm = (x_raw + 0.5) / max_dim
                y_norm = (y_raw + 0.5) / max_dim

            elif self.coord_embed == "rff":
                # Normalize to [-1, 1] for pixel centers (+0.5)
                # Do not distort by aspect ratio

                xc = x_raw + 0.5 - self.input_width / 2  # Centered X (pixels)
                yc = y_raw + 0.5 - self.input_height / 2  # Centered Y (pixels)

                # Normalize by half the max dimension to map the longest side roughly to [-1, 1]
                scale_factor = max_dim / 2.0

                x_norm = xc / scale_factor
                y_norm = yc / scale_factor

            # Stack and embed
            coords = jnp.stack(
                [x_norm, y_norm], axis=-1
            )  # (Seq_Len, Batch, Max_events, 2)
            pos_embedding = self.space_enc(coords)
        elif self.coord_embed == "embed":
            pos_embedding = self.space_enc(
                x_raw.astype(jnp.int32),
                y_raw.astype(jnp.int32),
            )
        elif self.coord_embed == "linear":
            coords = jnp.stack(
                [x_raw, y_raw], axis=-1
            )  # (Seq_Len, Batch, Max_events, 2)
            pos_embedding = self.space_enc(coords)
        else:
            raise ValueError(
                f"Unknown coord_embed type: {self.coord_embed}. Must be 'fourier' or 'embed'."
            )

        if not self.ignore_polarity:
            # Polarity embedding
            pol_embedding = self.pol_enc((pol_raw > 0).astype(jnp.int32))
        else:
            pol_embedding = (
                0.0 if self.aggregation_type == "temporal_gating" else 1.0
            )
        # Separate spatial and temporal embeddings
        if self.aggregation_type == "mult":
            x = time_embedding * pos_embedding * pol_embedding
        elif self.aggregation_type == "concat":
            if self.ignore_polarity:
                x = jnp.concatenate([time_embedding, pos_embedding], axis=-1)
            else:
                x = jnp.concatenate(
                    [time_embedding, pos_embedding, pol_embedding], axis=-1
                )
            x = self.aggregation_proj(x)
        elif self.aggregation_type == "temporal_gating":
            gate = nn.sigmoid(self.aggregation_proj(time_embedding))
            x = pos_embedding * gate + pol_embedding
        else:
            raise ValueError(f"Unknown aggregation_type: {self.aggregation_type}.")

        attn_mask = padding_mask[..., None, None, :]

        x = self.perceiver(x, attn_mask=attn_mask, train=False)
        attn_mask = None

        # Backbone Encoder Blocks
        for layer in self.backbone:
            x = layer(x, attn_mask=attn_mask, train=False)
        x = self.post_ln(x)

        # Pooling
        embedding = self.pooling(x)

        return embedding
