from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from tqdm import tqdm

from agents.feature_extractors.core import AbstractFEConfig, BaseFeatureExtractor
from agents.feature_extractors.layers.embeddings import EVAETemporalEmbedding
from utils.string2flax import string2flax


@dataclass
class EVAEFEConfig(AbstractFEConfig):
    input_height: int = 96
    input_width: int = 64
    # Architecture params from Supplemental Section A.1
    # ECN Layers: 64 -> 128 -> 1024
    ecn_layers: Tuple[int, ...] = (64, 128, 1024)
    # Encoder Hidden Layers: 256 -> latent_size * 2 (mean and logvar)
    encoder_layers: Tuple[int, ...] = (256, 16)
    # Decoder Hidden Layers: 128 -> 256 -> input_height * input_width (last dim calculated at runtime)
    decoder_layers: Tuple[int, ...] = (128, 256)

    latent_dim: int = 8  # "two output vectors of 1x8 each"

    # Loss params
    kl_beta_max: float = 0.001  # Target beta from Section B.2

    # Temporal embedding params
    time_embed_dim: int = 1024  # Matches last ECN layer

    dtype: str = "float32"

    def build_ctor(self) -> Callable[[], nn.Module]:
        config_dict = self.__dict__.copy()
        if isinstance(self.dtype, str):
            config_dict["dtype"] = string2flax(self.dtype)
        return partial(EVAEFeatureExtractor, **config_dict)


class EVAEFeatureExtractor(BaseFeatureExtractor):
    input_height: int
    input_width: int
    ecn_layers: Sequence[int]
    encoder_layers: Sequence[int]
    decoder_layers: Sequence[int]
    latent_dim: int
    kl_beta_max: float
    time_embed_dim: int
    dtype: Any = jnp.float32

    def setup(self):
        # ECN Feature Network
        self.ecn_blocks = [
            EncoderBlock(features=dim, dtype=self.dtype) for dim in self.ecn_layers
        ]

        # Temporal Embedding
        self.time_embed = EVAETemporalEmbedding(
            embed_dim=self.time_embed_dim, dtype=self.dtype
        )

        # Encoder (Context -> z)
        self.enc_l1 = nn.Dense(self.encoder_layers[0], dtype=self.dtype)
        self.enc_l2 = nn.Dense(self.encoder_layers[1], dtype=self.dtype)

        # Decoder (z -> Event Image)
        self.dec_l1 = nn.Dense(self.decoder_layers[0], dtype=self.dtype)
        self.dec_l2 = nn.Dense(self.decoder_layers[1], dtype=self.dtype)
        self.dec_out = nn.Dense(self.input_height * self.input_width, dtype=self.dtype)

    def encode(self, x_inp):
        """
        x_inp: [Batch, S, N, 4] or [Batch, N, 4] (pretraining) -> (t, x, y, p)
        S = Number of stacked observations
        N = Number of events per observation
        Returns: mu, logvar
        """
        # 1. Preprocessing
        t_raw = x_inp[..., 0]
        x_raw = x_inp[..., 1]
        y_raw = x_inp[..., 2]
        p_raw = x_inp[..., 3]

        # Mask for padding (assuming t < 0 is padding)
        mask = t_raw >= 0

        t_norm = self._normalize_time(t_raw, mask)

        # Origninal Code uses "none" normalization for x, y which corresponds to raw values
        # x_norm = x_raw
        # y_norm = y_raw
        # Need to normalize coord to prevent NaNs eventhough original uses none
        x_norm = x_raw / (self.input_width / 2.0) - 1.0
        y_norm = y_raw / (self.input_height / 2.0) - 1.0

        # Stack Spatial + Polarity: (x, y, p) -> Treat t separately
        feats = jnp.stack([x_norm, y_norm, p_raw], axis=-1)

        # ECN
        x = feats
        for i, block in enumerate(self.ecn_blocks):
            x = block(x)

        # Temporal Embedding
        t_emb = self.time_embed(t_norm)
        x = x + t_emb
        x = nn.relu(x)

        # Max Pool (Symmetric Function)
        mask_expanded = mask[..., None]
        x_masked = jnp.where(mask_expanded, x, -1e9)
        context = jnp.max(x_masked, axis=-2)  # [Batch, S, 1024]

        valid_window_mask = jnp.any(
            mask, axis=-1, keepdims=True
        )  # [Batch, S, 1] or [Batch, 1]

        # Broadcast mask to feature dim (1024)
        if valid_window_mask.ndim == 2:
            valid_window_mask = valid_window_mask[..., None]

        # Replace -1e9 with 0.0 where window was empty
        context = jnp.where(valid_window_mask, context, 0.0)

        # Encoder MLP
        h = nn.relu(self.enc_l1(context))
        h = nn.relu(self.enc_l2(h))

        # Split into mu and logvar
        mu = h[..., : self.latent_dim]
        logvar = h[..., self.latent_dim :]
        logvar = jnp.clip(logvar, -10, 10)

        return mu, logvar

    def decode(self, z):
        h = nn.relu(self.dec_l1(z))
        h = nn.relu(self.dec_l2(h))
        out = self.dec_out(h)
        out = nn.tanh(out)
        return out

    def reparameterize(self, rng, mu, logvar):
        std = jnp.exp(0.5 * logvar)
        eps = jax.random.normal(rng, logvar.shape, dtype=self.dtype)
        return mu + eps * std

    @nn.compact
    def __call__(self, x, rng, **kwargs):
        # x: [Batch, S, N, 4]
        assert len(x.shape) == 4, "Input must have shape [Batch, S, N, 4]"
        mu, logvar = self.encode(x)  # (B, S, latent_dim)
        z = self.reparameterize(rng, mu, logvar)
        z = z.reshape(z.shape[0], -1)  # Flatten S dimension: (B, S * latent_dim)
        z = jax.lax.stop_gradient(z)
        return z
        # mu = mu.reshape(mu.shape[0], -1)  # Flatten S dimension: (B, S * latent_dim)
        # mu = jax.lax.stop_gradient(mu)
        # return mu

    def _normalize_time(self, t, mask):
        t_raw = t[..., 0:1]
        t_final = jnp.max(t, axis=-1, keepdims=True)
        t_norm = (t_final - t_raw) / (t_final - t_raw + 1e-6)
        t_norm = jnp.where(mask, t_norm, 0.0)
        return t_norm

    def get_aux_loss(self, x, rng, global_step=0, **kwargs) -> float:
        # x: [Batch, N, 4]
        assert len(x.shape) == 3, "Input must have shape [Batch, N, 4]"

        mu, logvar = self.encode(x)

        rng_sample, _ = jax.random.split(rng)
        z = self.reparameterize(rng_sample, mu, logvar)

        recon_flat = self.decode(z)

        # Target: Accumulated event image
        target_img = self._create_event_image(x)
        target_flat = target_img.reshape(target_img.shape[0], -1)

        # Original Code: "variational loss" path = reconstruction (huber) + KL divergence

        # Huber Loss Reconstruction
        recon_loss = optax.huber_loss(recon_flat, target_flat)
        recon_loss = jnp.mean(jnp.sum(recon_loss, axis=-1))

        # KL Divergence
        kld = -0.5 * jnp.sum(1 + logvar - jnp.square(mu) - jnp.exp(logvar), axis=-1)
        kld_mean = jnp.mean(kld)

        # KL Annealing Schedule
        # Beta = 0 for it < 1000, then linear ramp to 1e-3
        beta = jnp.where(
            global_step < 1000, 0.0, self.kl_beta_max * ((global_step - 1000) / 10000.0)
        )
        beta = jnp.clip(beta, 0.0, self.kl_beta_max)

        return recon_loss + beta * kld_mean

    def _create_event_image(self, x):
        # Replicate reference accumulation logic
        t_raw, x_raw, y_raw, p_raw = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        mask = t_raw >= 0
        t_norm = self._normalize_time(t_raw, mask)

        vals = p_raw * t_norm  # Weight by timestamp as in reference
        vals = jnp.where(mask, vals, 0.0)

        # Flatten indices
        x_idx = jnp.clip(jnp.round(x_raw), 0, self.input_width - 1).astype(jnp.int32)
        y_idx = jnp.clip(jnp.round(y_raw), 0, self.input_height - 1).astype(jnp.int32)
        flat_indices = y_idx * self.input_width + x_idx

        def accumulate_single(indices, values):
            img = jnp.zeros((self.input_height * self.input_width,), dtype=self.dtype)
            # JAX equivalent of scatter_add
            img = img.at[indices].add(values)
            return jnp.clip(img, -1.0, 1.0)  # Reference clipping

        event_images = jax.vmap(accumulate_single)(flat_indices, vals)
        return event_images


class EncoderBlock(nn.Module):
    features: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.features, dtype=self.dtype)(x)
        # No BatchNorm since worse results for BRP-Full (see orginal EVAE code)
        x = nn.relu(x)
        return x


def pretrain_evae_module(
    fe_module,
    full_event_stream: np.ndarray,
    rng: jax.random.PRNGKey,
    learning_rate: float = 3e-4,
    iterations: int = 20000,
    batch_size: int = 50,
    seq_length: int = 2000,
):
    """
    Standalone pretraining loop for the eVAE feature extractor.
    Operates strictly on the feature extractor module and raw data arrays.
    """
    total_available_events = full_event_stream.shape[0]

    # 1. Initialize standalone FE parameters for the auxiliary task
    rng, init_rng = jax.random.split(rng)
    dummy_input = {"events": jnp.zeros((1, seq_length, 4), dtype=jnp.float32)}

    fe_params = fe_module.init(
        init_rng, dummy_input, rng=init_rng, method=fe_module.get_aux_loss
    )

    # 2. Create a temporary TrainState just for the Feature Extractor
    tx = optax.adam(learning_rate)
    state = TrainState.create(
        apply_fn=fe_module.apply,
        params=fe_params,
        tx=tx,
    )

    # 3. Define the JIT-compiled train step
    @jax.jit
    def train_step(state, batch, step_rng, step_idx):
        def loss_fn(params):
            loss = state.apply_fn(
                params,
                {"events": batch},
                method=fe_module.get_aux_loss,
                rng=step_rng,
                global_step=step_idx,
            )
            return loss

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return state, loss

    full_event_stream_jax = jnp.array(full_event_stream)

    # 4. Training Loop
    for i in tqdm(range(iterations), desc="Pre-training eVAE Module", colour="cyan"):
        rng, subrng, step_rng = jax.random.split(rng, 3)

        # Sample random start indices
        start_indices = jax.random.randint(
            subrng,
            shape=(batch_size,),
            minval=0,
            maxval=total_available_events - seq_length,
        )

        def get_slice(start_idx):
            return jax.lax.dynamic_slice(
                full_event_stream_jax, (start_idx, 0), (seq_length, 4)
            )

        batch = jax.vmap(get_slice)(start_indices)

        # Update
        state, loss = train_step(state, batch, step_rng, i)

    print(f"--- eVAE Module Pre-training Complete. Final Loss: {loss:.4f} ---")

    # Return only the optimized parameters
    return state.params


def collect_event_dataset(envs, args, target_total_events=500_000):
    """Collects a continuous stream of events using a random policy."""
    print(f"Collecting dataset of ~{target_total_events} events...")
    event_stream = []
    collected_count = 0
    obs, _ = envs.reset(seed=args.seed)

    def get_event_array(observation):
        if isinstance(observation, dict) and "events" in observation:
            return observation["events"]
        return observation

    pbar = tqdm(total=target_total_events, desc="Collecting Events", colour="yellow")

    while collected_count < target_total_events:
        action = envs.action_space.sample()
        next_obs, _, _, _, _ = envs.step(action)

        raw_obs_env0 = (
            {k: v[0][-1] for k, v in next_obs.items()}
            if isinstance(next_obs, dict)
            else next_obs[0][-1]
        )
        raw_events = get_event_array(raw_obs_env0)

        # Filter padding
        valid_mask = raw_events[..., 0] >= 0
        valid_events = raw_events[valid_mask]

        if len(valid_events) > 0:
            event_stream.append(valid_events)
            collected_count += len(valid_events)
            pbar.update(len(valid_events))

    pbar.close()
    full_event_stream = np.concatenate(event_stream, axis=0)
    print(f"Dataset Collected. Shape: {full_event_stream.shape}")

    return full_event_stream
