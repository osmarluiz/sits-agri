"""
IGARSS 2 - Generate Temporal Attention Figure
==============================================
Extracts attention weights from DTC models and generates
a figure showing which months are most important for each cluster.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from loguru import logger
import sys
sys.path.insert(0, '/mnt/d/sits/src')

from sits.clustering.models import DTCAutoencoderWithAttention, ClusteringLayer

# Paths
RESULTS_DIR = Path("/mnt/d/sits/experiments/igarss_2/results")
CLUSTERING_DIR = RESULTS_DIR / "clustering"
FIGURES_DIR = Path("/mnt/d/sits/experiments/igarss_2/latex/figures")

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

MONTHS = ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep']

# Colors matching the paper figures
CLUSTER_COLORS = {
    '1_ciclo': ['#1a9850', '#91cf60'],
    '2_ciclos': ['#d73027', '#fc8d59'],
    '3_ciclos': ['#542788', '#998ec3'],
}


def load_model_and_data(class_name, k=2):
    """Load trained DTC model and sample data."""
    model_path = CLUSTERING_DIR / class_name / f"k{k}" / "model.pt"
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Load autoencoder
    autoencoder = DTCAutoencoderWithAttention(
        input_dim=1,
        seq_len=12,
        hidden_dim=32,
        latent_dim=checkpoint['latent_dim'],
    )
    autoencoder.load_state_dict(checkpoint['autoencoder'])
    autoencoder.to(device)
    autoencoder.eval()

    # Load cluster layer
    cluster_layer = ClusteringLayer(
        n_clusters=checkpoint['n_clusters'],
        latent_dim=checkpoint['latent_dim'],
    )
    cluster_layer.load_state_dict(checkpoint['cluster_layer'])
    cluster_layer.to(device)
    cluster_layer.eval()

    # Load samples
    samples = np.load(CLUSTERING_DIR / class_name / "samples.npz")
    ndvi = samples['ndvi']

    # Load cluster labels
    results = np.load(CLUSTERING_DIR / class_name / f"k{k}" / "results.npz")
    labels = results['labels']

    return autoencoder, cluster_layer, ndvi, labels


def compute_attention_per_cluster(autoencoder, ndvi, labels, n_clusters, batch_size=10000):
    """Compute mean attention weights per cluster."""
    attention_per_cluster = {}

    with torch.no_grad():
        for cluster_id in range(n_clusters):
            mask = labels == cluster_id
            ndvi_cluster = ndvi[mask]

            # Sample if too large
            if len(ndvi_cluster) > 50000:
                idx = np.random.choice(len(ndvi_cluster), 50000, replace=False)
                ndvi_cluster = ndvi_cluster[idx]

            all_attention = []

            for start in range(0, len(ndvi_cluster), batch_size):
                end = min(start + batch_size, len(ndvi_cluster))
                batch = ndvi_cluster[start:end]

                X = torch.tensor(batch, dtype=torch.float32).unsqueeze(-1).to(device)
                attention_weights = autoencoder.get_attention_weights(X)
                all_attention.append(attention_weights.cpu().numpy())

            all_attention = np.concatenate(all_attention, axis=0)
            attention_per_cluster[cluster_id] = {
                'mean': all_attention.mean(axis=0),
                'std': all_attention.std(axis=0),
                'count': mask.sum(),
            }

    return attention_per_cluster


def plot_attention_figure():
    """Generate the temporal attention figure."""
    logger.info("Generating temporal attention figure...")

    class_names = ['1_ciclo', '2_ciclos', '3_ciclos']
    class_labels = ['1 cycle', '2 cycles', '3 cycles']

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for idx, (class_name, class_label) in enumerate(zip(class_names, class_labels)):
        logger.info(f"  Processing {class_name}...")

        autoencoder, cluster_layer, ndvi, labels = load_model_and_data(class_name, k=2)
        attention_data = compute_attention_per_cluster(autoencoder, ndvi, labels, n_clusters=2)

        ax = axes[idx]
        colors = CLUSTER_COLORS[class_name]

        x = np.arange(len(MONTHS))
        width = 0.35

        for cluster_id in range(2):
            data = attention_data[cluster_id]
            mean = data['mean']
            std = data['std']
            count = data['count']
            pct = count / len(labels) * 100

            offset = width * (cluster_id - 0.5)
            bars = ax.bar(x + offset, mean, width,
                         label=f'C{cluster_id} ({pct:.0f}%)',
                         color=colors[cluster_id], alpha=0.8)
            ax.errorbar(x + offset, mean, yerr=std, fmt='none',
                       color='black', capsize=2, alpha=0.5)

        ax.set_xlabel('Month')
        if idx == 0:
            ax.set_ylabel('Attention Weight')
        ax.set_title(class_label)
        ax.set_xticks(x)
        ax.set_xticklabels(MONTHS, rotation=45, ha='right')
        ax.legend(loc='upper right', fontsize=8)
        ax.set_ylim(0, None)
        ax.grid(True, alpha=0.3, axis='y')

        # Cleanup
        del autoencoder, cluster_layer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig_attention_weights.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'fig_attention_weights.pdf', bbox_inches='tight')
    plt.close()

    logger.info(f"  Saved: fig_attention_weights.png/pdf")


def main():
    logger.info("=" * 60)
    logger.info("Generating Temporal Attention Figure")
    logger.info("=" * 60)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_attention_figure()

    logger.info("\nDone!")


if __name__ == "__main__":
    main()
