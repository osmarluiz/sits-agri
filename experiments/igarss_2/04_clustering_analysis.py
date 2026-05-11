"""
IGARSS 2 - Clustering Analysis
==============================
Analisa subpadroes temporais dentro de cada classe de ciclo usando DTC.
Classes analisadas: 1_ciclo, 2_ciclos, 3_ciclos (excluindo cafe e background)
"""

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from loguru import logger

# Configuracao
IMAGE_PATH = "/mnt/d/sits/data/Plant23_ciclo"
CLASSIFICATION_PATH = Path("/mnt/d/sits/experiments/igarss_2/results/classification_5classes.tif")
OUTPUT_DIR = Path("/mnt/d/sits/experiments/igarss_2/results/clustering")

# Classes de ciclo para clustering (excluindo cafe=3 e background=4)
CYCLE_CLASSES = {
    0: "1_ciclo",
    1: "2_ciclos",
    2: "3_ciclos",
}

# Parametros de amostragem
N_SAMPLES = 500000  # 500k pixels por classe
GRID_SIZE = 50  # Amostragem espacial
SEED = 42

# Parametros do DTC
PRETRAIN_EPOCHS = 100
FINETUNE_EPOCHS = 200
HIDDEN_DIM = 32
LATENT_DIM = 8
BATCH_SIZE = 4096
K_VALUES = [2, 3]


def load_image_and_classification():
    """Carrega imagem e classificacao."""
    import rasterio

    # Imagem
    image_path = Path(IMAGE_PATH)
    if image_path.is_dir():
        tif_files = list(image_path.glob("*.tif"))
        image_path = tif_files[0]

    with rasterio.open(image_path) as src:
        image = src.read()
    logger.info(f"Imagem: {image.shape}")

    # Classificacao
    with rasterio.open(CLASSIFICATION_PATH) as src:
        classification = src.read(1)
    logger.info(f"Classificacao: {classification.shape}")

    return image, classification


def extract_pixels_spatial_grid(image, classification, target_class, n_samples, grid_size=50):
    """Extrai pixels usando amostragem espacial em grade."""
    height, width = classification.shape

    # Mascara da classe
    mask = classification == target_class
    n_total = np.sum(mask)
    logger.info(f"Pixels da classe {target_class}: {n_total:,}")

    if n_total == 0:
        return None, None

    rng = np.random.RandomState(SEED)

    all_rows = []
    all_cols = []

    n_cells_y = (height + grid_size - 1) // grid_size
    n_cells_x = (width + grid_size - 1) // grid_size

    logger.info(f"Grade: {n_cells_y}x{n_cells_x} celulas")

    # Amostrar de cada celula
    samples_per_cell = max(10, n_samples // (n_cells_y * n_cells_x) * 2)

    for i in range(n_cells_y):
        for j in range(n_cells_x):
            y_start = i * grid_size
            y_end = min((i + 1) * grid_size, height)
            x_start = j * grid_size
            x_end = min((j + 1) * grid_size, width)

            cell_mask = mask[y_start:y_end, x_start:x_end]
            cell_rows, cell_cols = np.where(cell_mask)

            if len(cell_rows) > 0:
                n_sample = min(samples_per_cell, len(cell_rows))
                idx = rng.choice(len(cell_rows), n_sample, replace=False)
                all_rows.extend(cell_rows[idx] + y_start)
                all_cols.extend(cell_cols[idx] + x_start)

    rows = np.array(all_rows)
    cols = np.array(all_cols)

    logger.info(f"Amostrado (grade): {len(rows):,} pixels")

    # Subamostragem se necessario
    if len(rows) > n_samples:
        idx = rng.choice(len(rows), n_samples, replace=False)
        rows = rows[idx]
        cols = cols[idx]
        logger.info(f"Subamostragem: {n_samples:,} pixels")

    # Extrair pixels
    pixels = image[:, rows, cols].T  # (n_samples, n_bands)

    return pixels, (rows, cols)


def extract_ndvi(pixels, n_timesteps=12):
    """Extrai NDVI de pixels BGRNIR."""
    n_samples, n_bands = pixels.shape
    n_bands_per_time = n_bands // n_timesteps

    # Normalizar
    pixels = pixels / 10000.0

    # Calcular NDVI (Red=2, NIR=3 em BGRNIR)
    ndvi = np.zeros((n_samples, n_timesteps), dtype=np.float32)

    for t in range(n_timesteps):
        band_start = t * n_bands_per_time
        red = pixels[:, band_start + 2]
        nir = pixels[:, band_start + 3]

        denominator = nir + red
        denominator[denominator == 0] = 1e-10
        ndvi[:, t] = (nir - red) / denominator

    return np.clip(ndvi, -1, 1)


def compute_cluster_profiles(ndvi, labels, n_clusters):
    """Calcula perfis medios por cluster."""
    profiles = {}
    for k in range(n_clusters):
        mask = labels == k
        if np.sum(mask) > 0:
            profiles[k] = {
                'mean': ndvi[mask].mean(axis=0),
                'std': ndvi[mask].std(axis=0),
                'count': int(np.sum(mask)),
            }
    return profiles


def main():
    logger.info("=" * 60)
    logger.info("Clustering Analysis para Classes Agricolas (5 Classes)")
    logger.info("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Importar funcoes de clustering diretamente (evita sits/__init__.py)
    import sys
    sys.path.insert(0, '/mnt/d/sits/src')
    from sits.clustering.pipeline import pretrain_autoencoder, finetune_dtc
    from sits.clustering.metrics import compute_clustering_metrics

    # Carregar dados
    image, classification = load_image_and_classification()

    all_results = {}

    # Processar cada classe agricola (incluindo cafe agora)
    for class_id, class_name in CYCLE_CLASSES.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Classe {class_id}: {class_name}")
        logger.info(f"{'='*60}")

        class_dir = OUTPUT_DIR / class_name
        class_dir.mkdir(exist_ok=True)

        # 1. Extrair pixels
        logger.info("[1/4] Extraindo pixels...")
        pixels, indices = extract_pixels_spatial_grid(
            image, classification, class_id, N_SAMPLES, GRID_SIZE
        )

        if pixels is None:
            logger.warning(f"Nenhum pixel encontrado para classe {class_id}")
            continue

        # 2. Extrair NDVI
        logger.info("[2/4] Calculando NDVI...")
        ndvi = extract_ndvi(pixels)

        # Salvar amostras
        np.savez_compressed(
            class_dir / 'samples.npz',
            ndvi=ndvi,
            rows=indices[0],
            cols=indices[1],
        )

        logger.info(f"  Amostras: {len(ndvi):,}, Shape: {ndvi.shape}")

        # 3. Pre-treino (1x para todos os K)
        logger.info("[3/4] Pre-treinando autoencoder...")
        model, embeddings = pretrain_autoencoder(
            ndvi=ndvi,
            device=device,
            epochs=PRETRAIN_EPOCHS,
            batch_size=BATCH_SIZE,
            hidden_dim=HIDDEN_DIM,
            latent_dim=LATENT_DIM,
            use_attention=True,
            verbose=True,
        )

        # 4. Fine-tuning para cada K
        logger.info("[4/4] Fine-tuning para K=2 e K=3...")

        class_results = {}

        for k in K_VALUES:
            logger.info(f"\n--- K={k} ---")

            labels, probs, final_emb, model_state = finetune_dtc(
                ndvi=ndvi,
                pretrained_model=model,
                embeddings=embeddings,
                n_clusters=k,
                device=device,
                epochs=FINETUNE_EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=True,
            )

            # Calcular perfis
            profiles = compute_cluster_profiles(ndvi, labels, k)

            # Salvar resultados
            k_dir = class_dir / f'k{k}'
            k_dir.mkdir(exist_ok=True)

            np.savez_compressed(
                k_dir / 'results.npz',
                labels=labels,
                probabilities=probs,
                embeddings=final_emb,
            )

            torch.save(model_state, k_dir / 'model.pt')

            # Metricas (converter para tipos Python nativos)
            metrics = model_state['metrics']
            metrics_serializable = {k: float(v) if hasattr(v, 'item') else v for k, v in metrics.items()}
            with open(k_dir / 'metrics.json', 'w') as f:
                json.dump(metrics_serializable, f, indent=2)

            # Salvar perfis
            profiles_serializable = {
                str(c): {
                    'mean': p['mean'].tolist(),
                    'std': p['std'].tolist(),
                    'count': p['count']
                }
                for c, p in profiles.items()
            }
            with open(k_dir / 'profiles.json', 'w') as f:
                json.dump(profiles_serializable, f, indent=2)

            # Plotar perfis
            plt.figure(figsize=(8, 5))
            months = ['Out', 'Nov', 'Dez', 'Jan', 'Fev', 'Mar',
                     'Abr', 'Mai', 'Jun', 'Jul', 'Ago', 'Set']
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

            for c, profile in profiles.items():
                mean = profile['mean']
                std = profile['std']
                count = profile['count']
                pct = count / len(labels) * 100

                plt.plot(months, mean, 'o-', label=f'Cluster {c} ({pct:.1f}%)',
                        color=colors[c % len(colors)], linewidth=2, markersize=6)
                plt.fill_between(months, mean - std, mean + std,
                               alpha=0.2, color=colors[c % len(colors)])

            plt.xlabel('Mes')
            plt.ylabel('NDVI')
            plt.title(f'{class_name} - K={k} (Silhouette: {metrics["silhouette"]:.4f})')
            plt.legend(loc='best')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(k_dir / 'profiles.png', dpi=150)
            plt.close()

            class_results[k] = {
                'metrics': metrics_serializable,
                'profiles': profiles_serializable,
                'distribution': {str(c): p['count'] for c, p in profiles.items()},
            }

            logger.info(f"  Silhouette: {metrics_serializable['silhouette']:.4f}")
            dist_str = ", ".join([f"C{c}: {p['count']:,}" for c, p in profiles.items()])
            logger.info(f"  Distribuicao: {dist_str}")

        all_results[class_name] = class_results

    # Salvar resumo geral
    with open(OUTPUT_DIR / 'clustering_summary.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    # Imprimir resumo
    logger.info(f"\n{'='*60}")
    logger.info("RESUMO FINAL")
    logger.info(f"{'='*60}")

    for class_name, results in all_results.items():
        logger.info(f"\n{class_name}:")
        for k, data in results.items():
            sil = data['metrics']['silhouette']
            logger.info(f"  K={k}: Silhouette={sil:.4f}")

    logger.info(f"\nResultados salvos em: {OUTPUT_DIR}")
    logger.info("Concluido!")


if __name__ == "__main__":
    main()
