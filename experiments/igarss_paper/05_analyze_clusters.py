"""
IGARSS Paper - Análise Detalhada dos Clusters
==============================================
Análise rigorosa dos padrões temporais identificados pelo clustering.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import find_peaks

# Paths
RESULTS_DIR = Path("/mnt/d/sits/experiments/igarss_paper/results")

# Meses do período (Out/2022 - Set/2023)
MONTHS = ['Out', 'Nov', 'Dez', 'Jan', 'Fev', 'Mar', 'Abr', 'Mai', 'Jun', 'Jul', 'Ago', 'Set']
MONTHS_EN = ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep']

# Cores para clusters
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


def load_clustering_results():
    """Load clustering results."""
    with open(RESULTS_DIR / 'clustering' / 'clustering_summary.json') as f:
        return json.load(f)


def analyze_profile(ndvi_mean, ndvi_std):
    """Analisa um perfil NDVI para extrair características fenológicas."""
    ndvi = np.array(ndvi_mean)
    std = np.array(ndvi_std)

    # Encontrar picos (máximos locais)
    peaks, properties = find_peaks(ndvi, height=0.4, prominence=0.05)

    # Encontrar vales (mínimos locais)
    valleys, _ = find_peaks(-ndvi, prominence=0.05)

    # Amplitude (max - min)
    amplitude = ndvi.max() - ndvi.min()

    # Mês do pico principal
    main_peak_month = np.argmax(ndvi)

    # NDVI médio geral
    mean_ndvi = ndvi.mean()

    # Variabilidade média (desvio padrão médio)
    mean_std = np.mean(std)

    # Coeficiente de variação temporal
    cv_temporal = ndvi.std() / ndvi.mean() if ndvi.mean() > 0 else 0

    return {
        'peaks': peaks.tolist(),
        'valleys': valleys.tolist(),
        'n_peaks': len(peaks),
        'amplitude': amplitude,
        'main_peak_month': main_peak_month,
        'main_peak_ndvi': ndvi.max(),
        'min_ndvi': ndvi.min(),
        'mean_ndvi': mean_ndvi,
        'mean_std': mean_std,
        'cv_temporal': cv_temporal,
        'ndvi_values': ndvi.tolist(),
    }


def print_analysis_report():
    """Gera relatório detalhado de análise."""
    results = load_clustering_results()

    print("=" * 80)
    print("ANÁLISE DETALHADA DOS CLUSTERS - IGARSS PAPER")
    print("=" * 80)

    for class_name in ['1_ciclo', '2_ciclos', '3_ciclos']:
        print(f"\n{'='*80}")
        print(f"CLASSE: {class_name.upper()}")
        print(f"{'='*80}")

        for k in ['2', '3']:
            k_data = results[class_name][k]
            n_total = sum(k_data['distribution'].values())

            print(f"\n--- K={k} (Silhouette: {k_data['metrics']['silhouette']:.4f}) ---")
            print(f"Davies-Bouldin: {k_data['metrics']['davies_bouldin']:.4f}")

            cluster_analyses = {}

            for cluster_id in sorted(k_data['profiles'].keys()):
                profile = k_data['profiles'][cluster_id]
                count = profile['count']
                pct = count / n_total * 100

                analysis = analyze_profile(profile['mean'], profile['std'])
                cluster_analyses[cluster_id] = analysis

                print(f"\n  Cluster {cluster_id} ({count:,} pixels, {pct:.1f}%):")
                print(f"    - Picos detectados: {analysis['n_peaks']} em meses {[MONTHS[p] for p in analysis['peaks']]}")
                print(f"    - Pico principal: {MONTHS[analysis['main_peak_month']]} (NDVI={analysis['main_peak_ndvi']:.3f})")
                print(f"    - NDVI mínimo: {analysis['min_ndvi']:.3f}")
                print(f"    - Amplitude: {analysis['amplitude']:.3f}")
                print(f"    - NDVI médio: {analysis['mean_ndvi']:.3f}")
                print(f"    - Variabilidade média (std): {analysis['mean_std']:.3f}")
                print(f"    - CV temporal: {analysis['cv_temporal']:.3f}")

            # Comparar clusters
            if k == '2':
                print(f"\n  >> DIFERENÇAS ENTRE CLUSTERS (K=2):")
                a0 = cluster_analyses['0']
                a1 = cluster_analyses['1']

                diff_amplitude = abs(a0['amplitude'] - a1['amplitude'])
                diff_mean = abs(a0['mean_ndvi'] - a1['mean_ndvi'])
                diff_peak = abs(a0['main_peak_month'] - a1['main_peak_month'])

                print(f"     - Diferença de amplitude: {diff_amplitude:.3f}")
                print(f"     - Diferença de NDVI médio: {diff_mean:.3f}")
                print(f"     - Diferença no timing do pico: {diff_peak} meses")

                # Interpretação
                if a0['amplitude'] > a1['amplitude']:
                    print(f"     - Cluster 0 tem maior contraste vegetativo (ciclo mais marcado)")
                else:
                    print(f"     - Cluster 1 tem maior contraste vegetativo (ciclo mais marcado)")

                if a0['mean_ndvi'] > a1['mean_ndvi']:
                    print(f"     - Cluster 0 tem vegetação mais densa em média")
                else:
                    print(f"     - Cluster 1 tem vegetação mais densa em média")


def plot_detailed_comparison():
    """Plota comparação detalhada dos clusters."""
    results = load_clustering_results()

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    class_names = ['1_ciclo', '2_ciclos', '3_ciclos']
    class_titles = ['1 Cycle', '2 Cycles', '3 Cycles']

    for row, (class_name, class_title) in enumerate(zip(class_names, class_titles)):
        # K=2
        ax1 = axes[row, 0]
        k2_data = results[class_name]['2']
        n_total = sum(k2_data['distribution'].values())

        for cluster_id in ['0', '1']:
            profile = k2_data['profiles'][cluster_id]
            mean = np.array(profile['mean'])
            std = np.array(profile['std'])
            count = profile['count']
            pct = count / n_total * 100

            ax1.plot(MONTHS, mean, 'o-', label=f'C{cluster_id} ({pct:.0f}%)',
                    color=COLORS[int(cluster_id)], linewidth=2, markersize=6)
            ax1.fill_between(MONTHS, mean - std, mean + std,
                           alpha=0.15, color=COLORS[int(cluster_id)])

        sil = k2_data['metrics']['silhouette']
        ax1.set_title(f'{class_title} - K=2 (Sil={sil:.3f})', fontsize=11, fontweight='bold')
        ax1.set_ylabel('NDVI')
        ax1.set_ylim(0, 1)
        ax1.legend(loc='upper right', fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)

        # K=3
        ax2 = axes[row, 1]
        k3_data = results[class_name]['3']
        n_total = sum(k3_data['distribution'].values())

        for cluster_id in ['0', '1', '2']:
            profile = k3_data['profiles'][cluster_id]
            mean = np.array(profile['mean'])
            std = np.array(profile['std'])
            count = profile['count']
            pct = count / n_total * 100

            ax2.plot(MONTHS, mean, 'o-', label=f'C{cluster_id} ({pct:.0f}%)',
                    color=COLORS[int(cluster_id)], linewidth=2, markersize=6)
            ax2.fill_between(MONTHS, mean - std, mean + std,
                           alpha=0.15, color=COLORS[int(cluster_id)])

        sil = k3_data['metrics']['silhouette']
        ax2.set_title(f'{class_title} - K=3 (Sil={sil:.3f})', fontsize=11, fontweight='bold')
        ax2.set_ylim(0, 1)
        ax2.legend(loc='upper right', fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)

        if row == 2:
            ax1.set_xlabel('Month')
            ax2.set_xlabel('Month')

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'figures' / 'fig5_cluster_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(RESULTS_DIR / 'figures' / 'fig5_cluster_comparison.pdf', bbox_inches='tight')
    plt.close()

    print("\nFigura salva: fig5_cluster_comparison.png/pdf")


def plot_phenological_interpretation():
    """Plota interpretação fenológica dos clusters K=2."""
    results = load_clustering_results()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    interpretations = {
        '1_ciclo': {
            '0': 'Ciclo curto\n(safra única, colheita precoce)',
            '1': 'Ciclo longo\n(safra única, maturação tardia)'
        },
        '2_ciclos': {
            '0': 'Safra + Safrinha\n(picos Jan/Jul)',
            '1': 'Safrinha tardia\n(picos Jan/Ago)'
        },
        '3_ciclos': {
            '0': 'Padrão irrigado A\n(ciclos curtos regulares)',
            '1': 'Padrão irrigado B\n(vegetação perene/alta variab.)'
        }
    }

    class_names = ['1_ciclo', '2_ciclos', '3_ciclos']
    class_titles = ['1 Cycle', '2 Cycles', '3 Cycles']

    for idx, (class_name, class_title) in enumerate(zip(class_names, class_titles)):
        ax = axes[idx]
        k2_data = results[class_name]['2']
        n_total = sum(k2_data['distribution'].values())

        for cluster_id in ['0', '1']:
            profile = k2_data['profiles'][cluster_id]
            mean = np.array(profile['mean'])
            count = profile['count']
            pct = count / n_total * 100

            label = interpretations[class_name][cluster_id]

            ax.plot(MONTHS, mean, 'o-',
                    label=f'C{cluster_id} ({pct:.0f}%)\n{label}',
                    color=COLORS[int(cluster_id)], linewidth=2.5, markersize=7)

            # Marcar picos
            peaks, _ = find_peaks(mean, height=0.4, prominence=0.05)
            for p in peaks:
                ax.annotate(MONTHS[p], (p, mean[p]), textcoords="offset points",
                           xytext=(0, 10), ha='center', fontsize=8, fontweight='bold',
                           color=COLORS[int(cluster_id)])

        sil = k2_data['metrics']['silhouette']
        ax.set_title(f'{class_title}\nSilhouette: {sil:.3f}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Month')
        if idx == 0:
            ax.set_ylabel('NDVI')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

        # Adicionar linhas de referência
        ax.axhline(y=0.3, color='brown', linestyle=':', alpha=0.5, linewidth=1)
        ax.axhline(y=0.6, color='green', linestyle=':', alpha=0.5, linewidth=1)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'figures' / 'fig6_phenological_interpretation.png', dpi=300, bbox_inches='tight')
    plt.savefig(RESULTS_DIR / 'figures' / 'fig6_phenological_interpretation.pdf', bbox_inches='tight')
    plt.close()

    print("Figura salva: fig6_phenological_interpretation.png/pdf")


def generate_latex_detailed_table():
    """Gera tabela LaTeX detalhada com características dos clusters."""
    results = load_clustering_results()

    latex = """\\begin{table*}[h]
\\centering
\\caption{Detailed Cluster Characteristics (K=2)}
\\label{tab:cluster_details}
\\begin{tabular}{llccccccc}
\\hline
\\textbf{Class} & \\textbf{Cluster} & \\textbf{\\%} & \\textbf{Peak Month} & \\textbf{Max NDVI} & \\textbf{Min NDVI} & \\textbf{Amplitude} & \\textbf{Mean NDVI} & \\textbf{Std} \\\\
\\hline
"""

    for class_name in ['1_ciclo', '2_ciclos', '3_ciclos']:
        k2_data = results[class_name]['2']
        n_total = sum(k2_data['distribution'].values())

        for cluster_id in ['0', '1']:
            profile = k2_data['profiles'][cluster_id]
            analysis = analyze_profile(profile['mean'], profile['std'])

            pct = profile['count'] / n_total * 100
            peak_month = MONTHS_EN[analysis['main_peak_month']]

            class_label = class_name.replace('_', ' ') if cluster_id == '0' else ''

            latex += f"{class_label} & C{cluster_id} & {pct:.0f}\\% & {peak_month} & "
            latex += f"{analysis['main_peak_ndvi']:.2f} & {analysis['min_ndvi']:.2f} & "
            latex += f"{analysis['amplitude']:.2f} & {analysis['mean_ndvi']:.2f} & {analysis['mean_std']:.2f} \\\\\n"

        if class_name != '3_ciclos':
            latex += "\\hline\n"

    latex += """\\hline
\\end{tabular}
\\end{table*}
"""

    with open(RESULTS_DIR / 'figures' / 'table3_cluster_details.tex', 'w') as f:
        f.write(latex)

    print("Tabela salva: table3_cluster_details.tex")


def main():
    # Relatório textual
    print_analysis_report()

    # Figuras
    print("\n" + "=" * 80)
    print("GERANDO FIGURAS...")
    print("=" * 80)

    plot_detailed_comparison()
    plot_phenological_interpretation()
    generate_latex_detailed_table()

    print("\nAnálise concluída!")


if __name__ == "__main__":
    main()
