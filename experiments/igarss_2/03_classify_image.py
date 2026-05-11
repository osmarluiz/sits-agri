"""
IGARSS 2 - Classificação da Imagem Completa (5 Classes)
========================================================
Aplica o melhor modelo (ResNet) na imagem completa para gerar mapa de classificação.
Classes: 1_ciclo, 2_ciclos, 3_ciclos, cafe, background
"""

import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from loguru import logger
import rasterio
from rasterio.transform import from_bounds

# Configuração
IMAGE_PATH = "/mnt/d/sits/data/Plant23_ciclo"
OUTPUT_DIR = Path("/mnt/d/sits/experiments/igarss_2/results")
MODEL_NAME = "ResNet"  # Melhor modelo (99.84%)

CLASS_NAMES = ['1_ciclo', '2_ciclos', '3_ciclos', 'cafe', 'background']
N_CLASSES = 5
BATCH_SIZE = 4096


# ============================================================
# MODELO (ResNet do benchmark)
# ============================================================

class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False) if in_channels != out_channels else nn.Identity()
        self.bn_shortcut = nn.BatchNorm1d(out_channels) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        residual = self.bn_shortcut(self.shortcut(x))
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        return self.relu(x + residual)


class ResNet(nn.Module):
    def __init__(self, in_channels, n_classes, n_filters=64):
        super().__init__()
        self.block1 = ResNetBlock(in_channels, n_filters)
        self.block2 = ResNetBlock(n_filters, n_filters * 2)
        self.block3 = ResNetBlock(n_filters * 2, n_filters * 2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(n_filters * 2, n_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.fc(self.gap(x).squeeze(-1))


# ============================================================
# FUNÇÕES
# ============================================================

def load_image(image_path):
    """Carrega imagem multi-temporal."""
    import rasterio
    from pathlib import Path

    path = Path(image_path)

    # Se for diretório, procurar arquivo .tif
    if path.is_dir():
        tif_files = list(path.glob("*.tif")) + list(path.glob("*.TIF"))
        if tif_files:
            path = tif_files[0]
        else:
            raise FileNotFoundError(f"Nenhum arquivo .tif em {path}")

    with rasterio.open(path) as src:
        image = src.read()
        profile = src.profile

    logger.info(f"Imagem carregada: {image.shape}")
    return image, profile


def classify_image(model, image, device, batch_size=BATCH_SIZE, tile_size=1000):
    """Classifica todos os pixels da imagem em tiles para economizar memória."""
    n_bands, height, width = image.shape
    n_timesteps = n_bands // 4

    logger.info(f"Classificando imagem {height}x{width} em tiles de {tile_size}x{tile_size}...")

    # Criar arrays de saída
    classification = np.zeros((height, width), dtype=np.uint8)

    model.eval()

    n_tiles_y = (height + tile_size - 1) // tile_size
    n_tiles_x = (width + tile_size - 1) // tile_size
    total_tiles = n_tiles_y * n_tiles_x
    tile_count = 0

    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            # Limites do tile
            y0 = ty * tile_size
            y1 = min(y0 + tile_size, height)
            x0 = tx * tile_size
            x1 = min(x0 + tile_size, width)

            # Extrair tile
            tile = image[:, y0:y1, x0:x1]
            tile_h, tile_w = tile.shape[1], tile.shape[2]
            n_pixels = tile_h * tile_w

            # Reshape: (bands, h, w) -> (n_pixels, 4, 12)
            pixels = tile.reshape(n_bands, -1).T  # (n_pixels, n_bands)
            pixels = pixels.reshape(n_pixels, n_timesteps, 4).transpose(0, 2, 1)
            pixels = pixels.astype(np.float32) / 10000.0

            # Classificar em batches
            tile_preds = np.zeros(n_pixels, dtype=np.uint8)

            with torch.no_grad():
                for i in range(0, n_pixels, batch_size):
                    end = min(i + batch_size, n_pixels)
                    batch = torch.FloatTensor(pixels[i:end]).to(device)
                    outputs = model(batch)
                    tile_preds[i:end] = outputs.argmax(dim=1).cpu().numpy()

            # Salvar no array de saída
            classification[y0:y1, x0:x1] = tile_preds.reshape(tile_h, tile_w)

            tile_count += 1
            if tile_count % 50 == 0 or tile_count == total_tiles:
                logger.info(f"  Tiles: {tile_count}/{total_tiles} ({tile_count/total_tiles*100:.1f}%)")

    return classification


def save_classification(classification, output_path, profile):
    """Salva classificação como GeoTiff."""
    profile_out = profile.copy()
    profile_out.update(
        dtype=rasterio.uint8,
        count=1,
        compress='lzw'
    )

    with rasterio.open(output_path, 'w', **profile_out) as dst:
        dst.write(classification.astype(np.uint8), 1)

    logger.info(f"Classificação salva: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    logger.info("=" * 60)
    logger.info("Classificação da Imagem Completa (5 Classes)")
    logger.info("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Carregar modelo
    model = ResNet(in_channels=4, n_classes=N_CLASSES).to(device)
    model_path = OUTPUT_DIR / f"{MODEL_NAME}.pt"
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    logger.info(f"Modelo carregado: {model_path}")

    # Carregar imagem
    image, profile = load_image(IMAGE_PATH)

    # Classificar
    classification = classify_image(model, image, device)

    # Estatísticas
    logger.info("\nDistribuição das classes:")
    for i, name in enumerate(CLASS_NAMES):
        count = np.sum(classification == i)
        pct = count / classification.size * 100
        logger.info(f"  {name}: {count:,} pixels ({pct:.2f}%)")

    # Salvar
    output_path = OUTPUT_DIR / "classification_5classes.tif"
    save_classification(classification, output_path, profile)

    logger.info("\nConcluído!")

    return classification


if __name__ == "__main__":
    main()
