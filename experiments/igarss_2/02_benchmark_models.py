"""
IGARSS 2 - Benchmark de Modelos (5 Classes)
============================================
Treina 8 modelos no dataset de 5 classes:
- 1_ciclo, 2_ciclos, 3_ciclos, cafe, background

Modelos:
- CNN: InceptionTime, ResNet
- Transformer: TST, ConvTran
- RNN: LSTM-Attention, GRU-Attention
- Hybrid: Transformer+LSTM
- Baseline: FCN
"""

import sys
sys.path.insert(0, '/mnt/d/sits/src')

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from pathlib import Path
from datetime import datetime
from loguru import logger

# Configuração
DATASET_PATH = "/mnt/d/sits/experiments/igarss_2/dataset_5classes.npz"
OUTPUT_DIR = Path("/mnt/d/sits/experiments/igarss_2/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 300
PATIENCE = 30
LR = 0.001

CLASS_NAMES = ['1_ciclo', '2_ciclos', '3_ciclos', 'cafe', 'background']

np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# MODELOS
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


class FCN(nn.Module):
    def __init__(self, in_channels, n_classes, n_filters=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, n_filters, kernel_size=8, padding=4, bias=False)
        self.bn1 = nn.BatchNorm1d(n_filters)
        self.conv2 = nn.Conv1d(n_filters, n_filters * 2, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(n_filters * 2)
        self.conv3 = nn.Conv1d(n_filters * 2, n_filters, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm1d(n_filters)
        self.relu = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(n_filters, n_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        return self.fc(self.gap(x).squeeze(-1))


class LSTMAttention(nn.Module):
    def __init__(self, in_channels, n_classes, hidden_size=128, n_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden_size, n_layers, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.fc = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, T, C)
        lstm_out, _ = self.lstm(x)  # (B, T, H*2)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = (lstm_out * attn_weights).sum(dim=1)
        return self.fc(context)


class GRUAttention(nn.Module):
    def __init__(self, in_channels, n_classes, hidden_size=128, n_layers=2):
        super().__init__()
        self.gru = nn.GRU(in_channels, hidden_size, n_layers, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.fc = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        gru_out, _ = self.gru(x)
        attn_weights = torch.softmax(self.attention(gru_out), dim=1)
        context = (gru_out * attn_weights).sum(dim=1)
        return self.fc(context)


class TransformerEncoder(nn.Module):
    def __init__(self, in_channels, n_classes, d_model=64, n_heads=4, n_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        encoder_layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, T, C)
        x = self.input_proj(x) + self.pos_enc[:, :x.size(1), :]
        x = self.transformer(x)
        return self.fc(x.mean(dim=1))


class ConvTran(nn.Module):
    def __init__(self, in_channels, n_classes, d_model=64, n_heads=4):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.pos_enc = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        encoder_layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, 2)
        self.fc = nn.Linear(d_model, n_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.permute(0, 2, 1)
        x = x + self.pos_enc[:, :x.size(1), :]
        x = self.transformer(x)
        return self.fc(x.mean(dim=1))


class TransformerLSTM(nn.Module):
    def __init__(self, in_channels, n_classes, d_model=64, hidden_size=64):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        encoder_layer = nn.TransformerEncoderLayer(d_model, 4, dim_feedforward=d_model*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, 2)
        self.lstm = nn.LSTM(d_model, hidden_size, 1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.input_proj(x) + self.pos_enc[:, :x.size(1), :]
        x = self.transformer(x)
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


# ============================================================
# FUNÇÕES DE TREINO
# ============================================================

def train_model(model, train_loader, val_loader, device, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """Treina modelo com early stopping."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    best_val_acc = 0
    patience_counter = 0
    best_state = None
    history = {'train_loss': [], 'val_acc': []}

    for epoch in range(max_epochs):
        # Train
        model.train()
        train_loss = 0
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)

        # Validate
        model.eval()
        val_preds = []
        with torch.no_grad():
            for X_b, _ in val_loader:
                val_preds.extend(model(X_b).argmax(1).cpu().numpy())

        val_acc = accuracy_score(val_loader.dataset.tensors[1].cpu().numpy(), val_preds)
        history['val_acc'].append(val_acc)
        scheduler.step(1 - val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, history, epoch + 1


def evaluate_model(model, test_loader, device):
    """Avalia modelo no conjunto de teste."""
    model.eval()
    test_preds = []
    test_true = []

    with torch.no_grad():
        for X_b, y_b in test_loader:
            test_preds.extend(model(X_b).argmax(1).cpu().numpy())
            test_true.extend(y_b.cpu().numpy())

    return {
        'accuracy': accuracy_score(test_true, test_preds),
        'f1_macro': f1_score(test_true, test_preds, average='macro'),
        'confusion_matrix': confusion_matrix(test_true, test_preds).tolist(),
        'predictions': test_preds,
        'true_labels': test_true
    }


# ============================================================
# MAIN
# ============================================================

def main():
    logger.info("=" * 60)
    logger.info("IGARSS 2 Benchmark - 8 Modelos (5 Classes)")
    logger.info("=" * 60)

    # Carregar dados
    data = np.load(DATASET_PATH)
    X = data['X'].astype(np.float32) / 10000.0
    y = data['y']

    logger.info(f"Dataset: {X.shape}")

    # Split: 50% train, 25% val, 25% test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.5, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp)

    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Dataloaders
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train).to(device), torch.LongTensor(y_train).to(device)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val).to(device), torch.LongTensor(y_val).to(device)),
        batch_size=BATCH_SIZE
    )
    test_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_test).to(device), torch.LongTensor(y_test).to(device)),
        batch_size=BATCH_SIZE
    )

    # Modelos a treinar (4 channels, 5 classes)
    n_classes = 5
    models_config = {
        'InceptionTime': lambda: InceptionTime(4, n_classes),
        'ResNet': lambda: ResNet(4, n_classes),
        'FCN': lambda: FCN(4, n_classes),
        'LSTM_Attention': lambda: LSTMAttention(4, n_classes),
        'GRU_Attention': lambda: GRUAttention(4, n_classes),
        'TST': lambda: TransformerEncoder(4, n_classes),
        'ConvTran': lambda: ConvTran(4, n_classes),
        'Transformer_LSTM': lambda: TransformerLSTM(4, n_classes),
    }

    results = {}

    for name, model_fn in models_config.items():
        logger.info(f"\n[{name}] Treinando...")

        model = model_fn().to(device)
        n_params = sum(p.numel() for p in model.parameters())

        model, history, epochs = train_model(model, train_loader, val_loader, device)
        metrics = evaluate_model(model, test_loader, device)

        results[name] = {
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'confusion_matrix': metrics['confusion_matrix'],
            'n_params': n_params,
            'epochs': epochs
        }

        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  F1-macro: {metrics['f1_macro']:.4f}")
        logger.info(f"  Params: {n_params:,}")
        logger.info(f"  Epochs: {epochs}")

        # Salvar modelo
        torch.save(model.state_dict(), OUTPUT_DIR / f"{name}.pt")

    # Resumo
    logger.info("\n" + "=" * 60)
    logger.info("RESUMO DO BENCHMARK")
    logger.info("=" * 60)
    logger.info(f"{'Modelo':<20} {'Acc':>10} {'F1':>10} {'Params':>12}")
    logger.info("-" * 55)

    for name, r in sorted(results.items(), key=lambda x: -x[1]['accuracy']):
        logger.info(f"{name:<20} {r['accuracy']:>10.4f} {r['f1_macro']:>10.4f} {r['n_params']:>12,}")

    # Salvar resultados
    results['metadata'] = {
        'dataset': DATASET_PATH,
        'timestamp': datetime.now().isoformat(),
        'class_names': CLASS_NAMES
    }

    with open(OUTPUT_DIR / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"\nResultados salvos em: {OUTPUT_DIR}")

    return results


if __name__ == "__main__":
    main()
