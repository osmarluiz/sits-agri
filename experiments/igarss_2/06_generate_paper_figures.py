"""
IGARSS 2 - Generate Publication Figures (5 Classes)
====================================================
Generates figures for the paper:
- Fig 1: Original RGB composite, Classification (5 classes), K=2 clusters
- Fig 2: Mean NDVI profiles per cluster (K=2 only)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from pathlib import Path
from loguru import logger
import rasterio

# Paths
RESULTS_DIR = Path("/mnt/d/sits/experiments/igarss_2/results")
FIGURES_DIR = Path("/mnt/d/sits/experiments/igarss_2/latex/figures")
ORIGINAL_IMAGE = Path("/mnt/d/sits/data/Plant23_ciclo")
CLASSIFICATION_IMAGE = RESULTS_DIR / "classification_5classes.tif"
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
# Classification colors (5 classes)
CLASS_COLORS = {
    0: '#2ca02c',  # 1_ciclo - green
    1: '#ff7f0e',  # 2_ciclos - orange
    2: '#9467bd',  # 3_ciclos - purple
    3: '#8B4513',  # cafe - brown
    4: '#7f7f7f',  # background - gray
}
CLASS_NAMES = ['1 cycle', '2 cycles', '3 cycles', 'Coffee', 'Background']

# Cluster colors for K=2 (8 colors: 3 classes x 2 + cafe + background)
CLUSTER_K2_COLORS = {
    # 1_ciclo clusters
    (0, 0): '#1a9850',  # dark green
    (0, 1): '#91cf60',  # light green
    # 2_ciclos clusters
    (1, 0): '#d73027',  # dark red/orange
    (1, 1): '#fc8d59',  # light orange
    # 3_ciclos clusters
    (2, 0): '#542788',  # dark purple
    (2, 1): '#998ec3',  # light purple
    # cafe (no clustering)
    (3, 0): '#8B4513',  # brown
    # background (no clustering)
    (4, 0): '#7f7f7f',  # gray
}

# Cluster colors for K=3 (11 colors: 3 classes x 3 + cafe + background)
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
    # cafe (no clustering)
    (3, 0): '#8B4513',  # brown
    # background (no clustering)
    (4, 0): '#7f7f7f',  # gray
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
    all_pixels_path = CLUSTERING_DIR / class_name / f"k{k}" / "all_pixels.npz"
    if all_pixels_path.exists():
        data = np.load(all_pixels_path)
        samples = np.load(CLUSTERING_DIR / class_name / "samples.npz")
        results = np.load(CLUSTERING_DIR / class_name / f"k{k}" / "results.npz")
        return {
            'rows': data['rows'],
            'cols': data['cols'],
            'labels': data['labels'],
            'ndvi': samples['ndvi'],
            'sample_labels': results['labels'],
        }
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
    """Create RGB composite from original image."""
    logger.info("Creating RGB composite...")
    feb_idx = 4  # February

    with rasterio.open(ORIGINAL_IMAGE) as src:
        red = src.read(feb_idx * 4 + 3)
        green = src.read(feb_idx * 4 + 2)
        blue = src.read(feb_idx * 4 + 1)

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

    colors = CLUSTER_K2_COLORS if k == 2 else CLUSTER_K3_COLORS

    # Fill ALL pixels with their base class color first
    for class_id in range(5):
        mask = classification == class_id
        r, g, b = hex_to_rgb(colors[(class_id, 0)])
        rgb[mask] = [r, g, b]

    # Overlay cluster colors for cycle classes only (0, 1, 2)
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


def plot_figure_5_ndvi_profiles():
    """Plot NDVI profiles per cluster (K=2 only)."""
    logger.info("Generating Figure 5: NDVI profiles...")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

    class_names = ['1_ciclo', '2_ciclos', '3_ciclos']
    class_labels = ['1 cycle', '2 cycles', '3 cycles']

    # K=2 only
    for idx, (class_name, class_label) in enumerate(zip(class_names, class_labels)):
        ax = axes[idx]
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
        ax.set_xlabel('Month')
        if idx == 0:
            ax.set_ylabel('NDVI')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig5_ndvi_profiles.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'fig5_ndvi_profiles.pdf', bbox_inches='tight')
    plt.close()

    logger.info("  Saved: fig5_ndvi_profiles.png/pdf")


def plot_combined_figure():
    """Create a combined 1x3 horizontal figure with maps (K=2 only)."""
    logger.info("Generating combined figure (1x3)...")

    classification = load_classification()

    rgb_original = create_rgb_composite()
    rgb_classification = create_classification_image(classification)
    rgb_k2 = create_cluster_image(classification, k=2)

    ds = 4  # Downsample

    fig, axes = plt.subplots(1, 3, figsize=(16, 10))

    # (a) Original
    axes[0].imshow(rgb_original[::ds, ::ds])
    axes[0].axis('off')
    axes[0].set_title('(a) RGB Composite')

    # (b) Classification
    axes[1].imshow(rgb_classification[::ds, ::ds])
    axes[1].axis('off')
    patches = [mpatches.Patch(color=CLASS_COLORS[i], label=CLASS_NAMES[i]) for i in range(5)]
    axes[1].legend(handles=patches, loc='lower right', framealpha=0.9, fontsize=8)
    axes[1].set_title('(b) Classification (5 classes)')

    # (c) K=2
    axes[2].imshow(rgb_k2[::ds, ::ds])
    axes[2].axis('off')
    legend_k2 = [
        ('1c-C0', CLUSTER_K2_COLORS[(0, 0)]), ('1c-C1', CLUSTER_K2_COLORS[(0, 1)]),
        ('2c-C0', CLUSTER_K2_COLORS[(1, 0)]), ('2c-C1', CLUSTER_K2_COLORS[(1, 1)]),
        ('3c-C0', CLUSTER_K2_COLORS[(2, 0)]), ('3c-C1', CLUSTER_K2_COLORS[(2, 1)]),
        ('Coffee', CLUSTER_K2_COLORS[(3, 0)]),
        ('BG', CLUSTER_K2_COLORS[(4, 0)]),
    ]
    patches = [mpatches.Patch(color=c, label=n) for n, c in legend_k2]
    axes[2].legend(handles=patches, loc='lower right', framealpha=0.9, fontsize=7, ncol=2)
    axes[2].set_title('(c) Sub-patterns (K=2)')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig_combined_maps.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(FIGURES_DIR / 'fig_combined_maps.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    logger.info("  Saved: fig_combined_maps.png/pdf")


def main():
    logger.info("=" * 60)
    logger.info("Generating Publication Figures for IGARSS 2 (5 Classes)")
    logger.info("=" * 60)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    classification = load_classification()
    logger.info(f"Classification shape: {classification.shape}")
    logger.info(f"Class distribution: {np.bincount(classification.flatten())}")

    # Generate combined figure
    plot_combined_figure()

    # Generate NDVI profiles
    plot_figure_5_ndvi_profiles()

    logger.info("\nAll figures generated successfully!")
    logger.info(f"Output directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
