import math

import numpy as np


def categorize_latents(events, attn_weights):
    """
    Categorizes latents into 'features' or 'noise' based on spatial variance.
    events: (N_events, 4) array of [t, x, y, polarity]
    attn_weights: (N_latents, N_events) averaged over heads
    """
    # Extract spatial coordinates (N_events, 2)
    coords = events[:, 1:3]

    # Normalize attention weights per latent to sum to 1
    w_sum = attn_weights.sum(axis=-1, keepdims=True) + 1e-8
    w_norm = attn_weights / w_sum

    # Calculate weighted centroids (N_latents, 2)
    centroids = np.sum(w_norm[:, :, None] * coords[None, :, :], axis=1)

    # Calculate weighted spatial variance (N_latents,)
    diffs = coords[None, :, :] - centroids[:, None, :]
    squared_distances = np.sum(diffs**2, axis=-1)
    variances = np.sum(w_norm * squared_distances, axis=-1)

    # Sort latents by variance
    sorted_indices = np.argsort(variances)

    # Lowest variance = highly structured/localized features
    feature_latents = sorted_indices[:2]
    # Highest variance = diffuse noise catchers
    noise_latents = sorted_indices[-1:]

    return feature_latents, noise_latents


import matplotlib.pyplot as plt


def plot_latent_decomposition(
    events, attn_weights, feature_idxs, noise_idxs, H=96, W=64
):
    """
    Renders the Latent Decomposition Grid using HxW heatmaps.
    events: (N_valid_events, 4)
    attn_weights: (N_latents, N_valid_events)
    """
    xs = events[:, 1]
    ys = events[:, 2]

    # Denormalize coordinates if they were scaled to [-1, 1]
    if xs.min() < 0:
        xs = ((xs + 1) / 2) * W
        ys = ((ys + 1) / 2) * H

    # Clip to ensure valid histogram binning
    xs = np.clip(xs, 0, W - 1e-5)
    ys = np.clip(ys, 0, H - 1e-5)

    cols = 1 + len(feature_idxs) + len(noise_idxs)

    # Make the figure slightly wider to accommodate the shared colorbar
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols + 1, 6), facecolor="white")
    if cols == 1:
        axes = [axes]

    # 1. Raw Noisy Input (Event Density)
    raw_img, _, _ = np.histogram2d(ys, xs, bins=[H, W], range=[[0, H], [0, W]])

    axes[0].set_facecolor("black")
    axes[0].imshow(raw_img, cmap="gray", origin="upper", interpolation="nearest")
    axes[0].set_title(
        "Raw Event Density\n(Signal + Noise)", fontsize=14, fontweight="bold"
    )
    axes[0].axis("off")

    plot_idx = 1

    # --- GLOBAL COLORMAP SETTINGS ---
    # 'inferno' or 'magma' look best on black backgrounds
    LATENT_CMAP = "inferno"
    VMIN = 0.0
    VMAX = 1.0

    # 2. Plot Feature Latents
    for lat_idx in feature_idxs:
        ax = axes[plot_idx]
        ax.set_facecolor("black")
        w = attn_weights[lat_idx]

        feature_img, _, _ = np.histogram2d(
            ys, xs, bins=[H, W], range=[[0, H], [0, W]], weights=w
        )

        ax.imshow(
            feature_img,
            cmap=LATENT_CMAP,
            origin="upper",
            interpolation="nearest",
            vmin=VMIN,
            vmax=VMAX,
        )
        ax.set_title(f"Feature Latent #{lat_idx}\n(Low Variance)", fontsize=14)
        ax.axis("off")
        plot_idx += 1

    # 3. Plot Noise Latents
    for lat_idx in noise_idxs:
        ax = axes[plot_idx]
        ax.set_facecolor("black")
        w = attn_weights[lat_idx]

        noise_img, _, _ = np.histogram2d(
            ys, xs, bins=[H, W], range=[[0, H], [0, W]], weights=w
        )

        # Use exact same cmap, vmin, and vmax
        im = ax.imshow(
            noise_img,
            cmap=LATENT_CMAP,
            origin="upper",
            interpolation="nearest",
            vmin=VMIN,
            vmax=VMAX,
        )
        ax.set_title(f"Noise Latent #{lat_idx}\n(High Variance)", fontsize=14)
        ax.axis("off")
        plot_idx += 1

    # --- SHARED COLORBAR ---
    # Adjust subplots to make room on the right for the colorbar
    plt.subplots_adjust(right=0.92)
    # Add axes for colorbar: [left, bottom, width, height]
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Absolute Attention Weight", fontsize=12, fontweight="bold")
    cbar.ax.tick_params(labelsize=10)

    return fig


def plot_all_latents_grid(events, attn_weights, H=96, W=64):
    """
    Renders a full grid of all latents using HxW heatmaps.
    events: (N_valid_events, 4) containing [t, x, y, polarity]
    attn_weights: (N_latents, N_valid_events)
    """
    xs = events[:, 1]
    ys = events[:, 2]

    if xs.min() < 0:
        xs = ((xs + 1) / 2) * W
        ys = ((ys + 1) / 2) * H

    xs = np.clip(xs, 0, W - 1e-5)
    ys = np.clip(ys, 0, H - 1e-5)

    N_latents = attn_weights.shape[0]
    total_plots = N_latents + 1

    cols = 6
    rows = math.ceil(total_plots / cols)

    fig, axes = plt.subplots(
        rows, cols, figsize=(2.5 * cols, 2.5 * rows), facecolor="white"
    )
    axes = axes.flatten()

    # --- FIX: Pre-compute all histograms to find the true global maximum ---
    latent_imgs = []
    for lat_idx in range(N_latents):
        w = attn_weights[lat_idx]
        latent_img, _, _ = np.histogram2d(
            ys, xs, bins=[H, W], range=[[0, H], [0, W]], weights=w
        )
        latent_imgs.append(latent_img)

    latent_imgs = np.array(latent_imgs)

    # Set VMAX dynamically based on the highest concentration of attention anywhere
    VMAX = latent_imgs.max()
    if VMAX <= 0:
        VMAX = 1.0  # Fallback safety
    VMIN = 0.0
    LATENT_CMAP = "inferno"

    # 1. Raw Noisy Input (Event Density)
    raw_img, _, _ = np.histogram2d(ys, xs, bins=[H, W], range=[[0, H], [0, W]])
    axes[0].set_facecolor("black")
    axes[0].imshow(raw_img, cmap="gray", origin="upper", interpolation="nearest")
    axes[0].set_title("Raw Event Density", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    im = None

    # 2. Plot All Pre-computed Latents
    for lat_idx in range(N_latents):
        ax = axes[lat_idx + 1]
        ax.set_facecolor("black")

        im = ax.imshow(
            latent_imgs[lat_idx],
            cmap=LATENT_CMAP,
            origin="upper",
            interpolation="nearest",
            vmin=VMIN,
            vmax=VMAX,
        )
        ax.set_title(f"Latent #{lat_idx}", fontsize=10)
        ax.axis("off")

    # 3. Hide any unused subplots
    for i in range(total_plots, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()

    # --- SHARED COLORBAR ---
    fig.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])

    if im is not None:
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label(
            f"Attention Weight (Max: {VMAX:.3f})", fontsize=12, fontweight="bold"
        )
        cbar.ax.tick_params(labelsize=10)

    return fig
