"""
IGARSS 2 - Classify All Pixels into Clusters
=============================================
Applies the trained DTC models to ALL pixels (not just sampled ones)
to generate complete cluster maps for each cycle class.
"""

import numpy as np
import torch
import rasterio
from pathlib import Path
from loguru import logger
from tqdm import tqdm
import sys
sys.path.insert(0, '/mnt/d/sits/src')

from sits.clustering.models import DTCAutoencoderWithAttention, ClusteringLayer

# Paths
RESULTS_DIR = Path("/mnt/d/sits/experiments/igarss_2/results")
CLUSTERING_DIR = RESULTS_DIR / "clustering"
ORIGINAL_IMAGE = Path("/mnt/d/sits/data/Plant23_ciclo")
CLASSIFICATION_IMAGE = RESULTS_DIR / "classification_5classes.tif"

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")


def load_dtc_model(class_name, k):
    """Load trained DTC model (autoencoder + clustering layer)."""
    model_path = CLUSTERING_DIR / class_name / f"k{k}" / "model.pt"
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    autoencoder = DTCAutoencoderWithAttention(
        input_dim=1,
        seq_len=12,
        hidden_dim=32,
        latent_dim=checkpoint['latent_dim'],
    )
    autoencoder.load_state_dict(checkpoint['autoencoder'])
    autoencoder.to(device)
    autoencoder.eval()

    cluster_layer = ClusteringLayer(
        n_clusters=checkpoint['n_clusters'],
        latent_dim=checkpoint['latent_dim'],
    )
    cluster_layer.load_state_dict(checkpoint['cluster_layer'])
    cluster_layer.to(device)
    cluster_layer.eval()

    return autoencoder, cluster_layer


def compute_ndvi_for_pixels(src, rows, cols):
    """Compute NDVI time series for specific pixels."""
    n_pixels = len(rows)
    ndvi = np.zeros((n_pixels, 12), dtype=np.float32)

    for month in tqdm(range(12), desc="    Reading NDVI", leave=False):
        red_idx = month * 4 + 3
        nir_idx = month * 4 + 4

        red_full = src.read(red_idx).astype(np.float32)
        nir_full = src.read(nir_idx).astype(np.float32)

        red = red_full[rows, cols]
        nir = nir_full[rows, cols]

        denom = nir + red
        denom[denom == 0] = 1e-10
        ndvi[:, month] = (nir - red) / denom

        del red_full, nir_full

    return ndvi


def predict_clusters(autoencoder, cluster_layer, ndvi, batch_size=50000):
    """Predict cluster labels using the model."""
    n_samples = len(ndvi)
    labels = np.zeros(n_samples, dtype=np.int8)

    with torch.no_grad():
        for start in tqdm(range(0, n_samples, batch_size), desc="    Predicting", leave=False):
            end = min(start + batch_size, n_samples)
            batch = ndvi[start:end]

            X = torch.tensor(batch, dtype=torch.float32).unsqueeze(-1).to(device)
            embeddings = autoencoder.encode(X)
            probs = cluster_layer(embeddings)
            labels[start:end] = probs.argmax(dim=1).cpu().numpy()

    return labels


def process_single_class(class_name, class_id, classification, k, src):
    """Process a single class for a given K."""
    logger.info(f"  {class_name} (K={k})...")

    # Load model
    autoencoder, cluster_layer = load_dtc_model(class_name, k)

    # Get pixel coordinates
    rows, cols = np.where(classification == class_id)
    n_pixels = len(rows)
    logger.info(f"    {n_pixels:,} pixels")

    if n_pixels == 0:
        return

    # Compute NDVI
    ndvi = compute_ndvi_for_pixels(src, rows, cols)

    # Predict clusters
    labels = predict_clusters(autoencoder, cluster_layer, ndvi)

    # Report distribution
    unique, counts = np.unique(labels, return_counts=True)
    for u, c in zip(unique, counts):
        logger.info(f"    Cluster {u}: {c:,} ({100*c/n_pixels:.1f}%)")

    # Save results
    output_file = CLUSTERING_DIR / class_name / f"k{k}" / "all_pixels.npz"
    np.savez_compressed(output_file, rows=rows, cols=cols, labels=labels)
    logger.info(f"    Saved: {output_file}")

    # Cleanup
    del autoencoder, cluster_layer, ndvi, labels
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    logger.info("=" * 60)
    logger.info("Classifying All Pixels into Clusters (5 Classes)")
    logger.info("=" * 60)

    # Load classification
    with rasterio.open(CLASSIFICATION_IMAGE) as src:
        classification = src.read(1)

    logger.info(f"Classification shape: {classification.shape}")
    logger.info(f"Class distribution:")
    class_names_all = ['1_ciclo', '2_ciclos', '3_ciclos', 'cafe', 'background']
    for i, name in enumerate(class_names_all):
        count = (classification == i).sum()
        logger.info(f"  {name}: {count:,}")

    # Only cluster cycle classes (not cafe or background)
    class_names = ['1_ciclo', '2_ciclos', '3_ciclos']

    # Open image once and process all classes
    with rasterio.open(ORIGINAL_IMAGE) as src:
        for k in [2, 3]:
            logger.info(f"\n{'='*40}")
            logger.info(f"Processing K={k}")
            logger.info(f"{'='*40}")

            for class_id, class_name in enumerate(class_names):
                process_single_class(class_name, class_id, classification, k, src)

    logger.info("\nAll done!")


if __name__ == "__main__":
    main()
