"""
IGARSS Paper - Classificação da Imagem Completa
================================================
Aplica o melhor modelo na imagem completa para gerar mapa de classificação.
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
OUTPUT_DIR = Path("/mnt/d/sits/experiments/igarss_paper/results")
MODEL_NAME = "InceptionTime"  # Melhor modelo com resultado não-100%

CLASS_NAMES = ['1_ciclo', '2_ciclos', '3_ciclos', 'background']
BATCH_SIZE = 4096


# ============================================================
# MODELO (mesmo do benchmark)
# ============================================================

class InceptionModule(nn.Module):
    def __init__(self, in_channels, n_filters=32, kernel_sizes=[9, 19, 39], bottleneck=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_channels, bottleneck, kernel_size=1, bias=False)
        self.convs = nn.ModuleList([
            nn.Conv1d(bottleneck, n_filters, kernel_size=k, padding=k//2, bias=False)
            for k in kernel_sizes
        ])
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(in_channels, n_filters, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(n_filters * 4)
        self.relu = nn.ReLU()

    def forward(self, x):
        x_bn = self.bottleneck(x)
        outputs = [conv(x_bn) for conv in self.convs]
        outputs.append(self.conv_pool(self.maxpool(x)))
        return self.relu(self.bn(torch.cat(outputs, dim=1)))


class InceptionTime(nn.Module):
    def __init__(self, in_channels, n_classes, n_filters=32, depth=6):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(depth):
            in_ch = in_channels if i == 0 else n_filters * 4
            self.blocks.append(InceptionModule(in_ch, n_filters))
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(n_filters * 4, n_classes)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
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

    return classification, None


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
    logger.info("Classificação da Imagem Completa")
    logger.info("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Carregar modelo
    model = InceptionTime(in_channels=4, n_classes=4).to(device)
    model_path = OUTPUT_DIR / f"{MODEL_NAME}.pt"
    model.load_state_dict(torch.load(model_path, map_location=device))
    logger.info(f"Modelo carregado: {model_path}")

    # Carregar imagem
    image, profile = load_image(IMAGE_PATH)

    # Classificar
    classification, prob_map = classify_image(model, image, device)

    # Estatísticas
    logger.info("\nDistribuição das classes:")
    for i, name in enumerate(CLASS_NAMES):
        count = np.sum(classification == i)
        pct = count / classification.size * 100
        logger.info(f"  {name}: {count:,} pixels ({pct:.2f}%)")

    # Salvar
    output_path = OUTPUT_DIR / "classification_4classes.tif"
    save_classification(classification, output_path, profile)

    logger.info("\nConcluído!")

    return classification


if __name__ == "__main__":
    main()
