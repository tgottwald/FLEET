from typing import Any, Sequence, Union

import flax.linen as nn
import jax
import jax.numpy as jnp


class RandomFourierEncoder(nn.Module):
    output_dim: int = 64
    scale: float = 10.0
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        dense_dim = inputs.shape[-1]

        B = self.variable(
            "rff_constants",
            "B_matrix",
            lambda shape: jax.random.normal(
                self.make_rng("params"), shape, dtype=self.dtype
            )
            * self.scale,
            (dense_dim, self.output_dim // 2),
        ).value

        projected = inputs @ B
        return jnp.concatenate([jnp.sin(projected), jnp.cos(projected)], axis=-1)


class FourierEncoder(nn.Module):
    output_dim: int = 64
    max_wavelength: float = 10000.0
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        # inputs: (..., dense_dim)
        dense_dim = inputs.shape[-1]

        num_proj_freqs = self.output_dim // 2

        assert (
            num_proj_freqs % dense_dim == 0
        ), f"output_dim/2 ({num_proj_freqs}) must be divisible by input dim ({dense_dim})"

        freqs_per_dim = num_proj_freqs // dense_dim

        def init_AIAYN_matrix(key, shape):
            # shape: (dense_dim, num_proj_freqs)
            i = jnp.arange(freqs_per_dim, dtype=self.dtype)
            exponent = 2 * i / (freqs_per_dim * 2)
            freqs = 1.0 / (self.max_wavelength**exponent)

            B_blocks = []
            for d in range(dense_dim):
                row = jnp.zeros(num_proj_freqs, dtype=self.dtype)
                start = d * freqs_per_dim
                row = row.at[start : start + freqs_per_dim].set(freqs)
                B_blocks.append(row)

            return jnp.stack(B_blocks)

        # Shape: (input_dim, total_frequencies)
        B = self.param(
            "B_matrix",
            init_AIAYN_matrix,
            (dense_dim, num_proj_freqs),
        )  # (input_dim, total_frequencies)

        B = jax.lax.stop_gradient(B)

        projected = inputs @ B

        return jnp.concatenate([jnp.sin(projected), jnp.cos(projected)], axis=-1)


class LearnableGridEmbedding(nn.Module):
    hidden_dim: int = 64
    max_h: int = 94
    max_w: int = 64
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x_coords, y_coords):
        """
        x_coords, y_coords: (Batch, Len) Integer indices
        """
        # Shape: (max_w, Dim)
        x_embed = nn.Embed(
            num_embeddings=self.max_w, features=self.hidden_dim, dtype=self.dtype
        )(x_coords)
        # Shape: (max_h, Dim)
        y_embed = nn.Embed(
            num_embeddings=self.max_h, features=self.hidden_dim, dtype=self.dtype
        )(y_coords)

        return x_embed + y_embed


class EVAETemporalEmbedding(nn.Module):
    embed_dim: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, t):
        """
        Implements Eq (1) and Figure 6 from Supplemental.
        t: Normalized timestamps [Batch, N, 1], [Batch, N], [Batch, S, N, 1] or [Batch, S, N] in range [0, 1]
        """
        if t.ndim == 2:
            t = t[..., None]
        elif t.ndim == 3 and t.shape[-1] != 1:
            t = t[..., None]

        d = self.embed_dim // 2
        i = jnp.arange(d, dtype=self.dtype)

        denom = jnp.power(1000.0, i / d)

        args = (100.0 * t) / denom

        pe_sin = jnp.sin(args)
        pe_cos = jnp.cos(args)

        pe = jnp.concatenate(
            [pe_sin, pe_cos], axis=-1
        )  # [Batch, S, N, embed_dim] or [Batch, N, embed_dim]

        return pe
