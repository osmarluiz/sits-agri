"""
IGARSS Paper - Generate Figures
===============================
Generates publication-ready figures for the paper.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from loguru import logger

# Paths
RESULTS_DIR = Path("/mnt/d/sits/experiments/igarss_paper/results")
FIGURES_DIR = RESULTS_DIR / "figures"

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
CLASS_NAMES = ['1_ciclo', '2_ciclos', '3_ciclos', 'background']
CLASS_LABELS = ['1 cycle', '2 cycles', '3 cycles', 'Background']
CLASS_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


def load_benchmark_results():
    """Load benchmark results."""
    with open(RESULTS_DIR / 'benchmark_results.json') as f:
        return json.load(f)


def load_clustering_results():
    """Load clustering results."""
    with open(RESULTS_DIR / 'clustering' / 'clustering_summary.json') as f:
        return json.load(f)


def load_dataset():
    """Load the training dataset."""
    dataset_path = "/mnt/d/sits/sessions/igarss/annotation/dataset_4classes_hard.npz"
    data = np.load(dataset_path)
    return data['X'], data['y']


def compute_ndvi_profiles(X, y):
    """Compute NDVI profiles from BGRNIR data."""
    profiles = {}
    for class_id in range(4):
        mask = y == class_id
        X_class = X[mask]  # (n_samples, 4, 12)

        # Compute NDVI: (NIR - Red) / (NIR + Red)
        red = X_class[:, 2, :]  # Red is band 2 (B,G,R,NIR)
        nir = X_class[:, 3, :]  # NIR is band 3

        denom = nir + red
        denom[denom == 0] = 1e-10
        ndvi = (nir - red) / denom

        profiles[class_id] = {
            'mean': ndvi.mean(axis=0),
            'std': ndvi.std(axis=0),
            'count': len(ndvi),
        }
    return profiles


def plot_ndvi_profiles():
    """Plot NDVI profiles for all classes."""
    logger.info("Generating NDVI profiles figure...")

    X, y = load_dataset()
    profiles = compute_ndvi_profiles(X, y)

    fig, ax = plt.subplots(figsize=(7, 4))

    for class_id in range(4):
        p = profiles[class_id]
        mean = p['mean']
        std = p['std']

        ax.plot(MONTHS, mean, 'o-', label=CLASS_LABELS[class_id],
                color=CLASS_COLORS[class_id], linewidth=2, markersize=5)
        ax.fill_between(MONTHS, mean - std, mean + std,
                        alpha=0.2, color=CLASS_COLORS[class_id])

    ax.set_xlabel('Month')
    ax.set_ylabel('NDVI')
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_title('Mean NDVI Profiles by Class')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig1_ndvi_profiles.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'fig1_ndvi_profiles.pdf', bbox_inches='tight')
    plt.close()

    logger.info("  Saved: fig1_ndvi_profiles.png/pdf")


def plot_benchmark_results():
    """Plot benchmark results bar chart."""
    logger.info("Generating benchmark results figure...")

    results = load_benchmark_results()

    # Models to include (excluding ResNet which got 100%)
    models = ['FCN', 'InceptionTime', 'Transformer_LSTM', 'TST', 'ConvTran', 'GRU_Attention', 'LSTM_Attention']
    accuracies = [results[m]['accuracy'] * 100 for m in models]
    f1_scores = [results[m]['f1_macro'] * 100 for m in models]

    # Create bar chart
    fig, ax = plt.subplots(figsize=(8, 4))

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy (%)', color='#1f77b4')
    bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score (%)', color='#ff7f0e')

    ax.set_xlabel('Model')
    ax.set_ylabel('Score (%)')
    ax.set_title('Classification Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha='right')
    ax.set_ylim(90, 101)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig2_benchmark_results.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'fig2_benchmark_results.pdf', bbox_inches='tight')
    plt.close()

    logger.info("  Saved: fig2_benchmark_results.png/pdf")


def plot_confusion_matrix():
    """Plot confusion matrix for best model (InceptionTime - not 100%)."""
    logger.info("Generating confusion matrix figure...")

    results = load_benchmark_results()
    cm = np.array(results['InceptionTime']['confusion_matrix'])

    fig, ax = plt.subplots(figsize=(5, 4))

    im = ax.imshow(cm, cmap='Blues')

    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel('Count', rotation=-90, va="bottom")

    # Set ticks
    ax.set_xticks(np.arange(4))
    ax.set_yticks(np.arange(4))
    ax.set_xticklabels(CLASS_LABELS, rotation=45, ha='right')
    ax.set_yticklabels(CLASS_LABELS)

    # Add text annotations
    for i in range(4):
        for j in range(4):
            text = ax.text(j, i, cm[i, j], ha="center", va="center",
                           color="white" if cm[i, j] > cm.max()/2 else "black",
                           fontsize=11)

    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'InceptionTime Confusion Matrix (Acc: {results["InceptionTime"]["accuracy"]*100:.1f}%)')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig3_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'fig3_confusion_matrix.pdf', bbox_inches='tight')
    plt.close()

    logger.info("  Saved: fig3_confusion_matrix.png/pdf")


def plot_clustering_profiles():
    """Plot clustering profiles for K=2."""
    logger.info("Generating clustering profiles figure...")

    clustering_results = load_clustering_results()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    cluster_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for idx, class_name in enumerate(['1_ciclo', '2_ciclos', '3_ciclos']):
        ax = axes[idx]
        k2_data = clustering_results[class_name]['2']

        for cluster_id in range(2):
            profile = k2_data['profiles'][str(cluster_id)]
            mean = np.array(profile['mean'])
            std = np.array(profile['std'])
            count = profile['count']
            pct = count / sum(k2_data['distribution'].values()) * 100

            ax.plot(MONTHS, mean, 'o-',
                    label=f'Cluster {cluster_id} ({pct:.0f}%)',
                    color=cluster_colors[cluster_id],
                    linewidth=2, markersize=5)
            ax.fill_between(MONTHS, mean - std, mean + std,
                            alpha=0.2, color=cluster_colors[cluster_id])

        silhouette = k2_data['metrics']['silhouette']
        ax.set_title(f'{class_name.replace("_", " ")} (K=2, Sil={silhouette:.3f})')
        ax.set_xlabel('Month')
        if idx == 0:
            ax.set_ylabel('NDVI')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fig4_clustering_k2.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'fig4_clustering_k2.pdf', bbox_inches='tight')
    plt.close()

    logger.info("  Saved: fig4_clustering_k2.png/pdf")


def create_results_table():
    """Create LaTeX table for results."""
    logger.info("Generating results table...")

    results = load_benchmark_results()

    # Models to include (excluding ResNet which got 100%)
    models = ['FCN', 'InceptionTime', 'Transformer_LSTM', 'TST', 'ConvTran', 'GRU_Attention', 'LSTM_Attention']

    latex = """\\begin{table}[h]
\\centering
\\caption{Classification Results on Test Set (25\\%)}
\\label{tab:results}
\\begin{tabular}{lccc}
\\hline
\\textbf{Model} & \\textbf{Accuracy (\\%)} & \\textbf{F1-Score (\\%)} & \\textbf{Parameters} \\\\
\\hline
"""

    for model in models:
        r = results[model]
        acc = r['accuracy'] * 100
        f1 = r['f1_macro'] * 100
        params = r['n_params']
        latex += f"{model} & {acc:.1f} & {f1:.2f} & {params:,} \\\\\n"

    latex += """\\hline
\\end{tabular}
\\end{table}
"""

    with open(FIGURES_DIR / 'table1_results.tex', 'w') as f:
        f.write(latex)

    logger.info("  Saved: table1_results.tex")

    # Also create clustering results table
    clustering = load_clustering_results()

    latex2 = """\\begin{table}[h]
\\centering
\\caption{Clustering Results (Silhouette Score)}
\\label{tab:clustering}
\\begin{tabular}{lcc}
\\hline
\\textbf{Class} & \\textbf{K=2} & \\textbf{K=3} \\\\
\\hline
"""

    for class_name in ['1_ciclo', '2_ciclos', '3_ciclos']:
        k2_sil = clustering[class_name]['2']['metrics']['silhouette']
        k3_sil = clustering[class_name]['3']['metrics']['silhouette']
        latex2 += f"{class_name.replace('_', ' ')} & {k2_sil:.4f} & {k3_sil:.4f} \\\\\n"

    latex2 += """\\hline
\\end{tabular}
\\end{table}
"""

    with open(FIGURES_DIR / 'table2_clustering.tex', 'w') as f:
        f.write(latex2)

    logger.info("  Saved: table2_clustering.tex")


def main():
    logger.info("=" * 60)
    logger.info("Generating Figures for IGARSS Paper")
    logger.info("=" * 60)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Generate all figures
    plot_ndvi_profiles()
    plot_benchmark_results()
    plot_confusion_matrix()
    plot_clustering_profiles()
    create_results_table()

    logger.info("\nAll figures generated successfully!")
    logger.info(f"Output directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
