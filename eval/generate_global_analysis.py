import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform


def plot_selected_global_spatial_attention(
    event_data_path,
    attn_data_path,
    latent_indices,
    output_filename="selected_global_spatial_attention.pdf",
    H=96,
    W=64,
):
    print(f"Loading data for specific latents: {latent_indices}...")
    events_raw = np.load(event_data_path)["events"].squeeze(1)
    attn_raw = np.load(attn_data_path)["attn_weights"].squeeze(1)

    if attn_raw.ndim == 4:
        attn_raw = np.mean(attn_raw, axis=1)

    seq_len = len(events_raw)
    num_selected = len(latent_indices)

    # Store spatial attention
    spatial_maps = np.zeros((num_selected, H, W))

    print("Aggregating spatial attention...")
    for i in range(seq_len):
        ev = events_raw[i]
        aw = attn_raw[i]

        valid_mask = ev[:, 0] >= 0
        ev = ev[valid_mask]
        aw = aw[:, valid_mask]

        if len(ev) == 0:
            continue

        _, x, y = ev[:, 0], ev[:, 1], ev[:, 2]

        if x.min() < 0:
            x = ((x + 1) / 2) * W
            y = ((y + 1) / 2) * H

        x = np.clip(x, 0, W - 1e-5)
        y = np.clip(y, 0, H - 1e-5)

        # Track the raw attention mass for this frame
        for idx, latent_idx in enumerate(latent_indices):
            hist_sp, _, _ = np.histogram2d(
                y, x, bins=[H, W], range=[[0, H], [0, W]], weights=aw[latent_idx]
            )
            spatial_maps[idx] += hist_sp

    # Min-Max normalize each latent's spatial map to exactly [0, 1]
    for idx in range(num_selected):
        min_val = spatial_maps[idx].min()
        max_val = spatial_maps[idx].max()

        if max_val > min_val:
            spatial_maps[idx] = (spatial_maps[idx] - min_val) / (max_val - min_val)
        else:
            # Fallback if a latent accumulated exactly zero attention everywhere
            spatial_maps[idx] = np.zeros_like(spatial_maps[idx])

    # Setup the plot grid
    cols = min(6, num_selected)
    rows = math.ceil(num_selected / cols)

    # Reverted figsize to be tighter since individual colorbars are gone
    fig, axes = plt.subplots(
        rows, cols, figsize=(2.8 * cols, 2.8 * rows), facecolor="white"
    )

    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()

    print("Plotting with shared colormap...")

    im = None
    for idx, latent_idx in enumerate(latent_indices):
        ax = axes[idx]
        ax.set_facecolor("black")

        im = ax.imshow(
            spatial_maps[idx],
            origin="upper",
            cmap="viridis",
            interpolation="nearest",
            vmin=0.0,
            vmax=1.0,  # Shared strict [0, 1] scale
        )

        ax.set_title(f"Latent #{latent_idx}", fontsize=10, fontweight="bold")
        ax.axis("off")

    # Turn off unused subplot axes
    for i in range(num_selected, len(axes)):
        axes[i].axis("off")

    fig.tight_layout()

    # Make room for the shared colorbar on the right
    fig.subplots_adjust(right=0.9)

    # Add shared colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    if im is not None:
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Normalized Attention Mass", fontsize=9)

    fig.savefig(output_filename, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Successfully saved visualization to {output_filename}")


def generate_spatial_gif(
    event_data_path,
    attn_data_path,
    output_filename="spatial_attention_sequence.gif",
    H=96,
    W=64,
    fps=10,
):
    print(f"Starting GIF generation: {output_filename}...")
    events_raw = np.load(event_data_path)["events"].squeeze(1)
    attn_raw = np.load(attn_data_path)["attn_weights"].squeeze(1)

    if attn_raw.ndim == 4:
        attn_raw = np.mean(attn_raw, axis=1)

    seq_len = len(events_raw)
    N_latents = attn_raw.shape[1]
    cols = 6
    rows = math.ceil(N_latents / cols)

    # 1. Initialize the Figure and Axes (The Canvas)
    fig, axes = plt.subplots(
        rows, cols, figsize=(2.5 * cols, 2.5 * rows), facecolor="white"
    )
    axes = axes.flatten()
    fig.suptitle(
        "Per-Step Spatial Attention (Animation)", fontsize=16, fontweight="bold", y=0.98
    )

    # Store image references to update later
    imshow_objects = []

    # Initialize empty heatmaps
    for l in range(N_latents):
        ax = axes[l]
        ax.set_facecolor("black")
        ax.set_title(f"Latent #{l}", fontsize=10)
        ax.axis("off")
        # Initialize with zeros
        im = ax.imshow(
            np.zeros((H, W)),
            origin="upper",
            cmap="viridis",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        imshow_objects.append(im)

    for i in range(N_latents, len(axes)):
        axes[i].axis("off")

    fig.tight_layout()

    # 2. Define the Update Function (The Animator)
    def update(frame_idx):
        if frame_idx % 25 == 0:
            print(f"Rendering frame {frame_idx}/{seq_len}...")

        ev = events_raw[frame_idx]
        aw = attn_raw[frame_idx]

        valid_mask = ev[:, 0] >= 0
        ev = ev[valid_mask]
        aw = aw[:, valid_mask]

        if len(ev) == 0:
            # If frame is empty, clear latents
            for im in imshow_objects:
                im.set_data(np.zeros((H, W)))
            return imshow_objects

        _, x, y = ev[:, 0], ev[:, 1], ev[:, 2]

        # Denormalize coordinates if needed
        if x.min() < 0:
            x = ((x + 1) / 2) * W
            y = ((y + 1) / 2) * H
        x = np.clip(x, 0, W - 1e-5)
        y = np.clip(y, 0, H - 1e-5)

        # Update each latent sub-plot
        for l in range(N_latents):
            # Calculate 2D spatial mass for this specific frame
            hist_sp, _, _ = np.histogram2d(
                y, x, bins=[H, W], range=[[0, H], [0, W]], weights=aw[l]
            )

            # Update image data
            imshow_objects[l].set_data(hist_sp)

            # Dynamically adjust color scale so dim frames don't look black
            local_vmax = hist_sp.max() if hist_sp.max() > 1e-6 else 1.0
            imshow_objects[l].set_clim(vmin=0, vmax=local_vmax)

        return imshow_objects

    # 3. Create and Save Animation
    print("Compiling frames. This may take a while for long sequences...")
    anim = FuncAnimation(fig, update, frames=seq_len, interval=1000 / fps, blit=True)

    # Use PillowWriter for creating GIFs
    writer = PillowWriter(fps=fps)
    anim.save(output_filename, writer=writer, dpi=100)
    plt.close(fig)
    print(f"Successfully saved GIF to {output_filename}")


def render_clustered_matrix(overlap_matrix, N_latents, title, filename_prefix):
    """Helper function to cluster and render similarity matrices."""
    dist_matrix = np.clip(1.0 - overlap_matrix, 0.0, 1.0)
    np.fill_diagonal(dist_matrix, 0.0)
    condensed_dist = squareform(dist_matrix)

    linkage_matrix = linkage(condensed_dist, method="ward")
    clustered_indices = leaves_list(linkage_matrix)

    ordered_matrix = overlap_matrix[clustered_indices, :][:, clustered_indices]

    fig = plt.figure(figsize=(10, 9), facecolor="white")
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1, 5], height_ratios=[1, 5], wspace=0.03, hspace=0.03
    )

    ax_top = fig.add_subplot(gs[0, 1])
    dendrogram(
        linkage_matrix, ax=ax_top, color_threshold=0, above_threshold_color="black"
    )
    ax_top.axis("off")

    ax_left = fig.add_subplot(gs[1, 0])
    dendrogram(
        linkage_matrix,
        ax=ax_left,
        orientation="left",
        color_threshold=0,
        above_threshold_color="black",
    )
    ax_left.axis("off")
    ax_left.invert_yaxis()

    ax_main = fig.add_subplot(gs[1, 1])
    cax = ax_main.imshow(
        ordered_matrix, cmap="viridis", vmin=0.0, vmax=1.0, origin="upper"
    )

    tick_fontsize = 8 if N_latents <= 64 else 5
    ax_main.set_xticks(np.arange(N_latents))
    ax_main.set_yticks(np.arange(N_latents))
    ax_main.set_xticklabels(clustered_indices, rotation=90, fontsize=tick_fontsize)
    ax_main.set_yticklabels(clustered_indices, fontsize=tick_fontsize)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.6])
    cbar = fig.colorbar(cax, cax=cbar_ax)
    cbar.set_label("Cosine Similarity", fontsize=11, fontweight="bold")

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.95)

    fig.savefig(f"{filename_prefix}.svg", format="svg", bbox_inches="tight")
    fig.savefig(f"{filename_prefix}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {title} (SVG/PDF)")


def analyze_global_attention(
    event_data_path, attn_data_path, H=96, W=64, dt=1.0, num_bins=50
):
    print("Loading trajectory data...")
    events_raw = np.load(event_data_path)["events"].squeeze(1)
    attn_raw = np.load(attn_data_path)["attn_weights"].squeeze(1)

    if attn_raw.ndim == 4:
        attn_raw = np.mean(attn_raw, axis=1)

    seq_len = len(events_raw)
    N_latents = attn_raw.shape[1]

    print(f"Aggregating {seq_len} steps across {N_latents} latents...")

    global_spatial = np.zeros((N_latents, H, W))
    global_time_mass = np.zeros(
        (N_latents, H, W)
    )  # NEW: Accumulator for pixel-wise time tracking
    global_temporal = np.zeros((N_latents, num_bins))
    global_spatiotemporal = np.zeros((N_latents, num_bins, H, W))

    for i in range(seq_len):
        ev = events_raw[i]
        aw = attn_raw[i]

        valid_mask = ev[:, 0] >= 0
        ev = ev[valid_mask]
        aw = aw[:, valid_mask]

        if len(ev) == 0:
            continue

        t, x, y = ev[:, 0], ev[:, 1], ev[:, 2]

        if x.min() < 0:
            x = ((x + 1) / 2) * W
            y = ((y + 1) / 2) * H

        x = np.clip(x, 0, W - 1e-5)
        y = np.clip(y, 0, H - 1e-5)

        coords_3d = np.column_stack((t, y, x))

        for l in range(N_latents):
            # 1. Spatial Aggregation
            hist_sp, _, _ = np.histogram2d(
                y, x, bins=[H, W], range=[[0, H], [0, W]], weights=aw[l]
            )
            global_spatial[l] += hist_sp

            # NEW: Track weighted time per pixel
            hist_time_mass, _, _ = np.histogram2d(
                y, x, bins=[H, W], range=[[0, H], [0, W]], weights=aw[l] * t
            )
            global_time_mass[l] += hist_time_mass

            # 2. Temporal Aggregation
            hist_tp, _ = np.histogram(t, bins=num_bins, range=(0.0, dt), weights=aw[l])
            global_temporal[l] += hist_tp

            # 3. Spatio-Temporal Aggregation (3D Volume)
            hist_sptp, _ = np.histogramdd(
                coords_3d,
                bins=(num_bins, H, W),
                range=((0.0, dt), (0, H), (0, W)),
                weights=aw[l],
            )
            global_spatiotemporal[l] += hist_sptp

    print("Aggregation complete. Rendering standard visualizations...")

    cols = 6
    rows = math.ceil(N_latents / cols)

    # -----------------------------------------------------------------------
    # 1. Render Global Spatial Maps
    # -----------------------------------------------------------------------
    fig_sp, axes_sp = plt.subplots(
        rows, cols, figsize=(2.8 * cols, 2.8 * rows), facecolor="white"
    )
    axes_sp = axes_sp.flatten()

    for l in range(N_latents):
        ax = axes_sp[l]
        ax.set_facecolor("black")
        ax.imshow(
            global_spatial[l], origin="upper", cmap="viridis", interpolation="nearest"
        )
        ax.set_title(
            f"Latent #{l}\nMass: {global_spatial[l].sum():.1e}",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")

    for i in range(N_latents, len(axes_sp)):
        axes_sp[i].axis("off")

    fig_sp.suptitle(
        "Global Pure Spatial Attention Maps", fontsize=16, fontweight="bold", y=1.02
    )
    fig_sp.tight_layout()
    fig_sp.savefig("global_spatial_attention.svg", format="svg", bbox_inches="tight")
    plt.close(fig_sp)

    # -----------------------------------------------------------------------
    # 2. NEW: Render Spatio-Temporal Projection (Time-Surface) Maps
    # -----------------------------------------------------------------------
    fig_sptp, axes_sptp = plt.subplots(
        rows, cols, figsize=(2.8 * cols, 2.8 * rows), facecolor="white"
    )
    axes_sptp = axes_sptp.flatten()
    time_cmap = plt.get_cmap("turbo")

    for l in range(N_latents):
        ax = axes_sptp[l]
        ax.set_facecolor("black")

        # Calculate Average Time per pixel
        with np.errstate(divide="ignore", invalid="ignore"):
            avg_time = np.nan_to_num(global_time_mass[l] / global_spatial[l])

        # Map Time to Color (RGB)
        latent_rgba = time_cmap(avg_time / dt)

        # Map Attention Mass to Opacity (Alpha)
        local_vmax = global_spatial[l].max() if global_spatial[l].max() > 0 else 1.0
        latent_rgba[..., 3] = np.clip(global_spatial[l] / local_vmax, 0, 1)

        ax.imshow(latent_rgba, origin="upper", interpolation="nearest")
        ax.set_title(f"Latent #{l}", fontsize=10, fontweight="bold")
        ax.axis("off")

    for i in range(N_latents, len(axes_sptp)):
        axes_sptp[i].axis("off")

    fig_sptp.suptitle(
        "Global Spatio-Temporal Maps (Color = Time, Opacity = Attention Mass)",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )

    # Add shared colorbar
    cbar_ax = fig_sptp.add_axes([0.94, 0.15, 0.015, 0.7])
    sm = plt.cm.ScalarMappable(cmap=time_cmap, norm=plt.Normalize(vmin=0, vmax=dt))
    sm.set_array([])
    cbar = fig_sptp.colorbar(sm, cax=cbar_ax)
    cbar.set_label(f"Time [0, {dt}]", fontsize=11, fontweight="bold")

    fig_sptp.subplots_adjust(right=0.92)
    fig_sptp.savefig(
        "global_spatiotemporal_projection.svg", format="svg", bbox_inches="tight"
    )
    # fig_sptp.savefig(
    #     "global_spatiotemporal_projection.pdf", format="pdf", bbox_inches="tight"
    # )
    plt.close(fig_sptp)
    print("Saved Spatio-Temporal Projection Maps (SVG/PDF)")

    # -----------------------------------------------------------------------
    # 3. Render Global Temporal Profiles
    # -----------------------------------------------------------------------
    fig_tp, axes_tp = plt.subplots(
        rows, cols, figsize=(3 * cols, 2 * rows), facecolor="white"
    )
    axes_tp = axes_tp.flatten()

    VMAX = global_temporal.max() if global_temporal.max() > 0 else 1.0
    bin_centers = np.linspace(0, dt, num_bins)

    for l in range(N_latents):
        ax = axes_tp[l]
        ax.fill_between(bin_centers, global_temporal[l], color="tab:blue", alpha=0.8)
        ax.set_title(f"Latent #{l}", fontsize=10, fontweight="bold")
        ax.set_xlim(0, dt)
        ax.set_ylim(0, VMAX * 1.05)
        ax.tick_params(axis="both", labelsize=8)
        if (l) >= (rows - 1) * cols:
            ax.set_xlabel(f"Time [0, {dt}]", fontsize=9)

    for i in range(N_latents, len(axes_tp)):
        axes_tp[i].axis("off")

    fig_tp.suptitle(
        "Global Temporal Attention Profiles", fontsize=16, fontweight="bold", y=1.02
    )
    fig_tp.tight_layout()
    fig_tp.savefig("global_temporal_attention.svg", format="svg", bbox_inches="tight")
    plt.close(fig_tp)

    print("Rendering Similarity Matrices...")

    # -----------------------------------------------------------------------
    # 4. Compute and Render Pure Spatial Overlap
    # -----------------------------------------------------------------------
    spatial_flat = global_spatial.reshape(N_latents, -1)
    sp_norms = np.linalg.norm(spatial_flat, axis=1, keepdims=True) + 1e-8
    sp_normalized = spatial_flat / sp_norms
    spatial_overlap = np.dot(sp_normalized, sp_normalized.T)

    render_clustered_matrix(
        spatial_overlap,
        N_latents,
        "Global Spatial Latent Overlap (Hierarchically Clustered)",
        "global_spatial_overlap_clustered",
    )

    # -----------------------------------------------------------------------
    # 5. Compute and Render Spatio-Temporal Overlap
    # -----------------------------------------------------------------------
    sptp_flat = global_spatiotemporal.reshape(N_latents, -1)
    sptp_norms = np.linalg.norm(sptp_flat, axis=1, keepdims=True) + 1e-8
    sptp_normalized = sptp_flat / sptp_norms
    sptp_overlap = np.dot(sptp_normalized, sptp_normalized.T)

    render_clustered_matrix(
        sptp_overlap,
        N_latents,
        "Global Spatio-Temporal Latent Overlap (Time x H x W)",
        "global_spatiotemporal_overlap_clustered",
    )

    print("\nAll done!")


if __name__ == "__main__":
    EVENT_PATH = "tmp/cached_data/eval_raw_events.npz"
    ATTN_PATH = "tmp/cached_data/eval_attn_weights.npz"

    if os.path.exists(EVENT_PATH) and os.path.exists(ATTN_PATH):
        # analyze_global_attention(EVENT_PATH, ATTN_PATH, dt=0.05)
        # print("\n" + "=" * 40 + "\nStarting GIF Generation...\n" + "=" * 40)
        # generate_spatial_gif(EVENT_PATH, ATTN_PATH, H=96, W=64, fps=1 / 0.05)
        latents_to_visualize = [1, 2, 3, 7]
        plot_selected_global_spatial_attention(
            event_data_path=EVENT_PATH,
            attn_data_path=ATTN_PATH,
            latent_indices=latents_to_visualize,
            output_filename="tmp/selected_latents_attention.pdf",
            H=96,
            W=64,
        )
    else:
        print("Data files not found. Check paths.")
