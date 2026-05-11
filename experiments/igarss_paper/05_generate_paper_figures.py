"""
IGARSS Paper - Generate Publication Figures
============================================
Generates figures for the paper:
- Fig 1: Original RGB composite
- Fig 2: Classification image (4 classes)
- Fig 3: Cluster image K=2 (7 colors)
- Fig 4: Cluster image K=3 (10 colors)
- Fig 5: Mean NDVI profiles per cluster
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from pathlib import Path
from loguru import logger
import rasterio
from rasterio.windows import Window

# Paths
RESULTS_DIR = Path("/mnt/d/sits/experiments/igarss_paper/results")
FIGURES_DIR = Path("/mnt/d/sits/experiments/igarss_paper/latex/figures")
ORIGINAL_IMAGE = Path("/mnt/d/sits/data/Plant23_ciclo")
CLASSIFICATION_IMAGE = RESULTS_DIR / "classification_4classes.tif"
CLUSTERING_DIR = RESULTS_DIR / "clustering"

# Figure settings
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
})

MONTHS = ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep']

# Color schemes
# Classification colors (4 classes)
CLASS_COLORS = {
    0: '#2ca02c',  # 1_ciclo - green
    1: '#ff7f0e',  # 2_ciclos - orange
    2: '#9467bd',  # 3_ciclos - purple
    3: '#7f7f7f',  # background - gray
}
CLASS_NAMES = ['1 cycle', '2 cycles', '3 cycles', 'Background']

# Cluster colors for K=2 (7 colors total)
# Each cycle class gets 2 shades, background stays gray
CLUSTER_K2_COLORS = {
    # 1_ciclo clusters
    (0, 0): '#1a9850',  # 1_ciclo cluster 0 - dark green
    (0, 1): '#91cf60',  # 1_ciclo cluster 1 - light green
    # 2_ciclos clusters
    (1, 0): '#d73027',  # 2_ciclos cluster 0 - dark red/orange
    (1, 1): '#fc8d59',  # 2_ciclos cluster 1 - light orange
    # 3_ciclos clusters
    (2, 0): '#542788',  # 3_ciclos cluster 0 - dark purple
    (2, 1): '#998ec3',  # 3_ciclos cluster 1 - light purple
    # background
    (3, 0): '#7f7f7f',  # background - gray
}

# Cluster colors for K=3 (10 colors total)
CLUSTER_K3_COLORS = {
    # 1_ciclo clusters
    (0, 0): '#1a9850',  # dark green
    (0, 1): '#66bd63',  # medium green
    (0, 2): '#a6d96a',  # light green
    # 2_ciclos clusters
    (1, 0): '#d73027',  # dark red
    (1, 1): '#fc8d59',  # orange
    (1, 2): '#fee08b',  # light yellow-orange
    # 3_ciclos clusters
    (2, 0): '#542788',  # dark purple
    (2, 1): '#8073ac',  # medium purple
    (2, 2): '#b2abd2',  # light purple
    # background
    (3, 0): '#7f7f7f',  # gray
}


def hex_to_rgb(hex_color):
    """Convert hex color to RGB tuple (0-255)."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def load_classification():
    """Load classification image."""
    with rasterio.open(CLASSIFICATION_IMAGE) as src:
        return src.read(1)


def load_cluster_labels(class_name, k):
    """Load cluster labels and coordinates for a class."""
    # Try to load all_pixels.npz first (complete classification)
    all_pixels_path = CLUSTERING_DIR / class_name / f"k{k}" / "all_pixels.npz"
    if all_pixels_path.exists():
        data = np.load(all_pixels_path)
        # For profiles, we still need NDVI from samples.npz
        samples = np.load(CLUSTERING_DIR / class_name / "samples.npz")
        results = np.load(CLUSTERING_DIR / class_name / f"k{k}" / "results.npz")
        return {
            'rows': data['rows'],
            'cols': data['cols'],
            'labels': data['labels'],
            'ndvi': samples['ndvi'],  # Original samples for profile computation
            'sample_labels': results['labels'],  # Labels for original samples
        }
    # Fallback to original samples
    samples = np.load(CLUSTERING_DIR / class_name / "samples.npz")
    results = np.load(CLUSTERING_DIR / class_name / f"k{k}" / "results.npz")
    return {
        'rows': samples['rows'],
        'cols': samples['cols'],
        'labels': results['labels'],
        'ndvi': samples['ndvi'],
        'sample_labels': results['labels'],
    }


def create_rgb_composite():
    """Create RGB composite from original image (using a representative month)."""
    logger.info("Creating RGB composite...")

    # Read bands for February (peak vegetation) - bands are BGRNIR x 12 months
    # Month indices: Oct=0, Nov=1, Dec=2, Jan=3, Feb=4, Mar=5, ...
    # Band order per month: B=0, G=1, R=2, NIR=3
    feb_idx = 4  # February

    with rasterio.open(ORIGINAL_IMAGE) as src:
        # Read R, G, B for February
        red = src.read(feb_idx * 4 + 3)    # Red band
        green = src.read(feb_idx * 4 + 2)  # Green band
        blue = src.read(feb_idx * 4 + 1)   # Blue band

    # Normalize to 0-255 (assuming values are in 0-1 range or need scaling)
    def normalize_band(band, percentile_low=2, percentile_high=98):
        vmin = np.percentile(band[band > 0], percentile_low)
        vmax = np.percentile(band[band > 0], percentile_high)
        band_norm = np.clip((band - vmin) / (vmax - vmin), 0, 1)
        return (band_norm * 255).astype(np.uint8)

    rgb = np.stack([
        normalize_band(red),
        normalize_band(green),
        normalize_band(blue)
    ], axis=-1)

    return rgb


def create_classification_image(classification):
    """Create colored classification image."""
    logger.info("Creating classification image...")

    h, w = classification.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, hex_color in CLASS_COLORS.items():
        mask = classification == class_id
        r, g, b = hex_to_rgb(hex_color)
        rgb[mask] = [r, g, b]

    return rgb


def create_cluster_image(classification, k):
    """Create colored cluster image with K clusters per class."""
    logger.info(f"Creating cluster image for K={k}...")

    h, w = classification.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    # Color scheme
    colors = CLUSTER_K2_COLORS if k == 2 else CLUSTER_K3_COLORS

    # First, fill ALL pixels with their base class color (cluster 0 as default)
    # This ensures non-sampled pixels still have a color
    for class_id in range(4):
        mask = classification == class_id
        r, g, b = hex_to_rgb(colors[(class_id, 0)])
        rgb[mask] = [r, g, b]

    # Then overlay the sampled pixels with their actual cluster colors
    class_names = ['1_ciclo', '2_ciclos', '3_ciclos']
    for class_id, class_name in enumerate(class_names):
        data = load_cluster_labels(class_name, k)

        for cluster_id in range(k):
            cluster_mask = data['labels'] == cluster_id
            rows = data['rows'][cluster_mask]
            cols = data['cols'][cluster_mask]

            r, g, b = hex_to_rgb(colors[(class_id, cluster_id)])
            rgb[rows, cols] = [r, g, b]

        logger.info(f"  {class_name}: {len(data['labels'])} samples colored")

    return rgb


def plot_figure_1_original(rgb, downsample=4):
    """Plot Figure 1: Original RGB composite."""
    logger.info("Generating Figure 1: Original RGB...")

    # Downsample for visualization
    rgb_small = rgb[::downsample, ::downsample]

    fig, ax = plt.subplots(figsize=(6, 12))
    ax.imshow(rgb_small)
    ax.axis('off')
    ax.set_title('(a) RGB Composite (February 2023)')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig1_original_rgb.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(FIGURES_DIR / 'fig1_original_rgb.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    logger.info("  Saved: fig1_original_rgb.png/pdf")


def plot_figure_2_classification(class_rgb, downsample=4):
    """Plot Figure 2: Classification result."""
    logger.info("Generating Figure 2: Classification...")

    rgb_small = class_rgb[::downsample, ::downsample]

    fig, ax = plt.subplots(figsize=(6, 12))
    ax.imshow(rgb_small)
    ax.axis('off')

    # Legend
    patches = [mpatches.Patch(color=CLASS_COLORS[i], label=CLASS_NAMES[i]) for i in range(4)]
    ax.legend(handles=patches, loc='lower right', framealpha=0.9)
    ax.set_title('(b) Crop Cycle Classification')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig2_classification.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(FIGURES_DIR / 'fig2_classification.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    logger.info("  Saved: fig2_classification.png/pdf")


def plot_figure_3_clusters_k2(cluster_rgb, downsample=4):
    """Plot Figure 3: Cluster results K=2."""
    logger.info("Generating Figure 3: Clusters K=2...")

    rgb_small = cluster_rgb[::downsample, ::downsample]

    fig, ax = plt.subplots(figsize=(6, 12))
    ax.imshow(rgb_small)
    ax.axis('off')

    # Legend with cluster names
    legend_items = [
        ('1 cycle - C0', CLUSTER_K2_COLORS[(0, 0)]),
        ('1 cycle - C1', CLUSTER_K2_COLORS[(0, 1)]),
        ('2 cycles - C0', CLUSTER_K2_COLORS[(1, 0)]),
        ('2 cycles - C1', CLUSTER_K2_COLORS[(1, 1)]),
        ('3 cycles - C0', CLUSTER_K2_COLORS[(2, 0)]),
        ('3 cycles - C1', CLUSTER_K2_COLORS[(2, 1)]),
        ('Background', CLUSTER_K2_COLORS[(3, 0)]),
    ]
    patches = [mpatches.Patch(color=c, label=n) for n, c in legend_items]
    ax.legend(handles=patches, loc='lower right', framealpha=0.9, fontsize=7)
    ax.set_title('(c) Sub-patterns (K=2)')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig3_clusters_k2.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(FIGURES_DIR / 'fig3_clusters_k2.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    logger.info("  Saved: fig3_clusters_k2.png/pdf")


def plot_figure_4_clusters_k3(cluster_rgb, downsample=4):
    """Plot Figure 4: Cluster results K=3."""
    logger.info("Generating Figure 4: Clusters K=3...")

    rgb_small = cluster_rgb[::downsample, ::downsample]

    fig, ax = plt.subplots(figsize=(6, 12))
    ax.imshow(rgb_small)
    ax.axis('off')

    # Legend with cluster names
    legend_items = [
        ('1 cycle - C0', CLUSTER_K3_COLORS[(0, 0)]),
        ('1 cycle - C1', CLUSTER_K3_COLORS[(0, 1)]),
        ('1 cycle - C2', CLUSTER_K3_COLORS[(0, 2)]),
        ('2 cycles - C0', CLUSTER_K3_COLORS[(1, 0)]),
        ('2 cycles - C1', CLUSTER_K3_COLORS[(1, 1)]),
        ('2 cycles - C2', CLUSTER_K3_COLORS[(1, 2)]),
        ('3 cycles - C0', CLUSTER_K3_COLORS[(2, 0)]),
        ('3 cycles - C1', CLUSTER_K3_COLORS[(2, 1)]),
        ('3 cycles - C2', CLUSTER_K3_COLORS[(2, 2)]),
        ('Background', CLUSTER_K3_COLORS[(3, 0)]),
    ]
    patches = [mpatches.Patch(color=c, label=n) for n, c in legend_items]
    ax.legend(handles=patches, loc='lower right', framealpha=0.9, fontsize=6)
    ax.set_title('(d) Sub-patterns (K=3)')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig4_clusters_k3.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(FIGURES_DIR / 'fig4_clusters_k3.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    logger.info("  Saved: fig4_clusters_k3.png/pdf")


def plot_figure_5_ndvi_profiles():
    """Plot Figure 5: Mean NDVI profiles per cluster (K=2 and K=3)."""
    logger.info("Generating Figure 5: NDVI profiles (K=2 and K=3)...")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)

    class_names = ['1_ciclo', '2_ciclos', '3_ciclos']
    class_labels = ['1 cycle', '2 cycles', '3 cycles']

    # Row 0: K=2
    for idx, (class_name, class_label) in enumerate(zip(class_names, class_labels)):
        ax = axes[0, idx]
        data = load_cluster_labels(class_name, k=2)

        cluster_colors = [CLUSTER_K2_COLORS[(idx, 0)], CLUSTER_K2_COLORS[(idx, 1)]]
        labels_for_profiles = data.get('sample_labels', data['labels'])

        for cluster_id in range(2):
            mask = labels_for_profiles == cluster_id
            ndvi_cluster = data['ndvi'][mask]

            mean = ndvi_cluster.mean(axis=0)
            std = ndvi_cluster.std(axis=0)
            count = mask.sum()
            pct = count / len(labels_for_profiles) * 100

            ax.plot(MONTHS, mean, 'o-',
                    label=f'C{cluster_id} ({pct:.0f}%)',
                    color=cluster_colors[cluster_id],
                    linewidth=2, markersize=4)
            ax.fill_between(MONTHS, mean - std, mean + std,
                            alpha=0.2, color=cluster_colors[cluster_id])

        ax.set_title(class_label)
        if idx == 0:
            ax.set_ylabel('NDVI (K=2)')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Row 1: K=3
    for idx, (class_name, class_label) in enumerate(zip(class_names, class_labels)):
        ax = axes[1, idx]
        data = load_cluster_labels(class_name, k=3)

        cluster_colors = [CLUSTER_K3_COLORS[(idx, 0)], CLUSTER_K3_COLORS[(idx, 1)], CLUSTER_K3_COLORS[(idx, 2)]]
        labels_for_profiles = data.get('sample_labels', data['labels'])

        for cluster_id in range(3):
            mask = labels_for_profiles == cluster_id
            ndvi_cluster = data['ndvi'][mask]

            mean = ndvi_cluster.mean(axis=0)
            std = ndvi_cluster.std(axis=0)
            count = mask.sum()
            pct = count / len(labels_for_profiles) * 100

            ax.plot(MONTHS, mean, 'o-',
                    label=f'C{cluster_id} ({pct:.0f}%)',
                    color=cluster_colors[cluster_id],
                    linewidth=2, markersize=4)
            ax.fill_between(MONTHS, mean - std, mean + std,
                            alpha=0.2, color=cluster_colors[cluster_id])

        ax.set_xlabel('Month')
        if idx == 0:
            ax.set_ylabel('NDVI (K=3)')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig5_ndvi_profiles.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'fig5_ndvi_profiles.pdf', bbox_inches='tight')
    plt.close()

    logger.info("  Saved: fig5_ndvi_profiles.png/pdf")


def plot_combined_figure():
    """Create a combined 2x2 figure with all maps."""
    logger.info("Generating combined figure...")

    # Load all images
    classification = load_classification()

    rgb_original = create_rgb_composite()
    rgb_classification = create_classification_image(classification)
    rgb_k2 = create_cluster_image(classification, k=2)
    rgb_k3 = create_cluster_image(classification, k=3)

    # Downsample for visualization
    ds = 4

    fig, axes = plt.subplots(2, 2, figsize=(10, 20))

    # (a) Original
    axes[0, 0].imshow(rgb_original[::ds, ::ds])
    axes[0, 0].axis('off')
    axes[0, 0].set_title('(a) RGB Composite')

    # (b) Classification
    axes[0, 1].imshow(rgb_classification[::ds, ::ds])
    axes[0, 1].axis('off')
    patches = [mpatches.Patch(color=CLASS_COLORS[i], label=CLASS_NAMES[i]) for i in range(4)]
    axes[0, 1].legend(handles=patches, loc='lower right', framealpha=0.9, fontsize=7)
    axes[0, 1].set_title('(b) Classification')

    # (c) K=2
    axes[1, 0].imshow(rgb_k2[::ds, ::ds])
    axes[1, 0].axis('off')
    legend_k2 = [
        ('1c-C0', CLUSTER_K2_COLORS[(0, 0)]), ('1c-C1', CLUSTER_K2_COLORS[(0, 1)]),
        ('2c-C0', CLUSTER_K2_COLORS[(1, 0)]), ('2c-C1', CLUSTER_K2_COLORS[(1, 1)]),
        ('3c-C0', CLUSTER_K2_COLORS[(2, 0)]), ('3c-C1', CLUSTER_K2_COLORS[(2, 1)]),
        ('BG', CLUSTER_K2_COLORS[(3, 0)]),
    ]
    patches = [mpatches.Patch(color=c, label=n) for n, c in legend_k2]
    axes[1, 0].legend(handles=patches, loc='lower right', framealpha=0.9, fontsize=6, ncol=2)
    axes[1, 0].set_title('(c) Sub-patterns (K=2)')

    # (d) K=3
    axes[1, 1].imshow(rgb_k3[::ds, ::ds])
    axes[1, 1].axis('off')
    legend_k3 = [
        ('1c-C0', CLUSTER_K3_COLORS[(0, 0)]), ('1c-C1', CLUSTER_K3_COLORS[(0, 1)]), ('1c-C2', CLUSTER_K3_COLORS[(0, 2)]),
        ('2c-C0', CLUSTER_K3_COLORS[(1, 0)]), ('2c-C1', CLUSTER_K3_COLORS[(1, 1)]), ('2c-C2', CLUSTER_K3_COLORS[(1, 2)]),
        ('3c-C0', CLUSTER_K3_COLORS[(2, 0)]), ('3c-C1', CLUSTER_K3_COLORS[(2, 1)]), ('3c-C2', CLUSTER_K3_COLORS[(2, 2)]),
        ('BG', CLUSTER_K3_COLORS[(3, 0)]),
    ]
    patches = [mpatches.Patch(color=c, label=n) for n, c in legend_k3]
    axes[1, 1].legend(handles=patches, loc='lower right', framealpha=0.9, fontsize=5, ncol=2)
    axes[1, 1].set_title('(d) Sub-patterns (K=3)')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig_combined_maps.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(FIGURES_DIR / 'fig_combined_maps.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    logger.info("  Saved: fig_combined_maps.png/pdf")


def main():
    logger.info("=" * 60)
    logger.info("Generating Publication Figures for IGARSS Paper")
    logger.info("=" * 60)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load classification
    classification = load_classification()
    logger.info(f"Classification shape: {classification.shape}")
    logger.info(f"Class distribution: {np.bincount(classification.flatten())}")

    # Generate individual figures
    rgb_original = create_rgb_composite()
    plot_figure_1_original(rgb_original)

    rgb_classification = create_classification_image(classification)
    plot_figure_2_classification(rgb_classification)

    rgb_k2 = create_cluster_image(classification, k=2)
    plot_figure_3_clusters_k2(rgb_k2)

    rgb_k3 = create_cluster_image(classification, k=3)
    plot_figure_4_clusters_k3(rgb_k3)

    plot_figure_5_ndvi_profiles()

    # Generate combined figure
    plot_combined_figure()

    logger.info("\nAll figures generated successfully!")
    logger.info(f"Output directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
