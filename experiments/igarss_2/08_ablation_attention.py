"""
IGARSS 2 - Ablation Study: With vs Without Attention
=====================================================
Compares DTC clustering performance with and without attention mechanism.
"""

import json
import numpy as np
import torch
from pathlib import Path
from loguru import logger
import sys
sys.path.insert(0, '/mnt/d/sits/src')

from sits.clustering.pipeline import pretrain_autoencoder, finetune_dtc

# Paths
RESULTS_DIR = Path("/mnt/d/sits/experiments/igarss_2/results")
CLUSTERING_DIR = RESULTS_DIR / "clustering"
ABLATION_DIR = RESULTS_DIR / "ablation_attention"

# Classes
CYCLE_CLASSES = {
    0: "1_ciclo",
    1: "2_ciclos",
    2: "3_ciclos",
}

# Parameters (same as main clustering)
PRETRAIN_EPOCHS = 100
FINETUNE_EPOCHS = 200
HIDDEN_DIM = 32
LATENT_DIM = 8
BATCH_SIZE = 4096
K = 2  # Focus on K=2 since it performs better

SEED = 42


def run_ablation():
    logger.info("=" * 60)
    logger.info("Ablation Study: With vs Without Attention")
    logger.info("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    ABLATION_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    for class_id, class_name in CYCLE_CLASSES.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Class: {class_name}")
        logger.info(f"{'='*50}")

        # Load samples (already computed)
        samples_path = CLUSTERING_DIR / class_name / "samples.npz"
        samples = np.load(samples_path)
        ndvi = samples['ndvi']
        logger.info(f"Samples: {len(ndvi):,}")

        class_results = {}

        for use_attention in [True, False]:
            attention_str = "with_attention" if use_attention else "without_attention"
            logger.info(f"\n--- {attention_str} ---")

            # Pretrain autoencoder
            logger.info("Pretraining autoencoder...")
            model, embeddings = pretrain_autoencoder(
                ndvi=ndvi,
                device=device,
                epochs=PRETRAIN_EPOCHS,
                batch_size=BATCH_SIZE,
                hidden_dim=HIDDEN_DIM,
                latent_dim=LATENT_DIM,
                use_attention=use_attention,
                verbose=True,
            )

            # Fine-tune DTC
            logger.info("Fine-tuning DTC...")
            labels, probs, final_emb, model_state = finetune_dtc(
                ndvi=ndvi,
                pretrained_model=model,
                embeddings=embeddings,
                n_clusters=K,
                device=device,
                epochs=FINETUNE_EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=True,
            )

            # Get metrics
            metrics = model_state['metrics']
            metrics_clean = {
                'silhouette': float(metrics['silhouette']),
                'davies_bouldin': float(metrics['davies_bouldin']),
                'calinski_harabasz': float(metrics['calinski_harabasz']),
            }

            class_results[attention_str] = metrics_clean

            logger.info(f"  Silhouette: {metrics_clean['silhouette']:.4f}")
            logger.info(f"  Davies-Bouldin: {metrics_clean['davies_bouldin']:.4f}")
            logger.info(f"  Calinski-Harabasz: {metrics_clean['calinski_harabasz']:.2e}")

            # Cleanup
            del model, embeddings, labels, probs, final_emb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        results[class_name] = class_results

    # Save results
    with open(ABLATION_DIR / "ablation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print summary table
    logger.info(f"\n{'='*60}")
    logger.info("SUMMARY: Ablation Study Results (K=2)")
    logger.info(f"{'='*60}")
    logger.info(f"{'Class':<12} {'Metric':<12} {'With Attn':<12} {'Without':<12} {'Diff':<10}")
    logger.info("-" * 60)

    for class_name, class_data in results.items():
        with_attn = class_data['with_attention']
        without_attn = class_data['without_attention']

        for metric in ['silhouette', 'davies_bouldin']:
            w = with_attn[metric]
            wo = without_attn[metric]
            diff = w - wo
            diff_pct = (diff / wo) * 100 if wo != 0 else 0

            # For Davies-Bouldin, lower is better, so negative diff is improvement
            if metric == 'davies_bouldin':
                improvement = "better" if diff < 0 else "worse"
            else:
                improvement = "better" if diff > 0 else "worse"

            logger.info(f"{class_name:<12} {metric:<12} {w:<12.4f} {wo:<12.4f} {diff:+.4f} ({improvement})")

    logger.info(f"\nResults saved to: {ABLATION_DIR / 'ablation_results.json'}")


if __name__ == "__main__":
    run_ablation()
