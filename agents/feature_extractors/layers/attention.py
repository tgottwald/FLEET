from typing import Any, Callable, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


class CrossAttentionBlock(nn.Module):
    num_heads: int
    dropout_rate: float = 0.0
    sow_weights: bool = False
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, latents, context, mask=None, train: bool = True):
        # latents: (Batch, Num_Latents, Dim) - The Queries
        # context: (Batch, Num_Events, Dim) - The Keys/Values (Events)
        # mask: (Batch, 1, 1, Num_Events) - Mask for context padding

        q = nn.LayerNorm(dtype=self.dtype)(latents)
        kv = nn.LayerNorm(dtype=self.dtype)(context)

        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            kernel_init=nn.initializers.orthogonal(1.0),
            deterministic=not train,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )(inputs_q=q, inputs_k=kv, inputs_v=kv, mask=mask, sow_weights=self.sow_weights)

        x = x + latents

        y = nn.LayerNorm(dtype=self.dtype)(x)
        y = nn.Dense(latents.shape[-1] * 4, dtype=self.dtype)(y)
        y = nn.gelu(y)
        y = nn.Dense(latents.shape[-1], dtype=self.dtype)(y)

        return x + y


class PerceiverCrossAttention(nn.Module):
    num_latents: int
    hidden_dim: int
    num_cross_attention_heads: int
    num_cross_attn_layers: int
    sow_attn_weights: bool = False
    dtype: Any = jnp.float32

    def setup(self):

        # Learnable Latent Queries [1, Num_Latents, Hidden]
        self.latents = self.param(
            "latents",
            nn.initializers.normal(stddev=0.02),
            (1, self.num_latents, self.hidden_dim),
            self.dtype,
        )

        # Cross Attention compresses N events -> K latents
        self.encoder_cross_attn_layers = [
            CrossAttentionBlock(
                num_heads=self.num_cross_attention_heads,
                sow_weights=self.sow_attn_weights,
                dtype=self.dtype,
            )
            for _ in range(self.num_cross_attn_layers)
        ]

    def __call__(self, x, attn_mask=None, train: bool = False):
        b = x.shape[0]
        # Tile latents to batch size: (Batch, Num_Latents, Hidden)
        latents = jnp.tile(self.latents, (b, 1, 1))

        for layer in self.encoder_cross_attn_layers:
            latents = layer(latents, x, mask=attn_mask)

        return latents


class TransformerEncoderLayer(nn.Module):
    hidden_dim: int
    num_heads: int
    dropout_rate: float = 0.0
    init_std: float = np.sqrt(2.0)
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, attn_mask=None, train: bool = True):
        residual = x
        x = nn.LayerNorm(dtype=self.dtype)(x) 

        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            kernel_init=nn.initializers.orthogonal(1.0),
            deterministic=not train,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )(inputs_q=x, inputs_k=x, inputs_v=x, mask=attn_mask)

        x = x + residual

        residual = x
        x = nn.LayerNorm(dtype=self.dtype)(x)

        x = nn.Dense(
            self.hidden_dim * 4,
            kernel_init=nn.initializers.orthogonal(self.init_std),
            dtype=self.dtype,
        )(x)
        x = nn.gelu(x)
        x = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.orthogonal(self.init_std),
            dtype=self.dtype,
        )(x)

        x = x + residual

        return x
