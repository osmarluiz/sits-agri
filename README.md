# sits-agri

Crop cycle classification and clustering experiments on Planet NICFI satellite image time series. Built on top of the [`sits`](https://github.com/osmarluiz/sits) toolkit.

## Papers

- **IGARSS 2026** — short conference paper, 4 classes (1_ciclo, 2_ciclos, 3_ciclos, background), 8-model benchmark + DTC clustering. Code in `experiments/igarss_paper/`.
- **Journal extension** (in progress) — 5 classes (adds `cafe`), expanded benchmark, attention-based interpretability. Code in `experiments/igarss_2/`.

## Repo structure

```
sits-agri/
├── notebooks/                  # Interactive workflow (anotacao -> clustering)
├── experiments/
│   ├── igarss_paper/           # IGARSS 2026 scripts
│   └── igarss_2/               # Journal extension scripts
└── docs/SETUP.md               # Setup instructions (incl. data transfer)
```

## Quick start

```bash
# 1. Clone
git clone https://github.com/osmarluiz/sits-agri.git
cd sits-agri

# 2. Create env (conda example)
conda create -n sits-agri python=3.10 -y
conda activate sits-agri

# 3. Install (pulls sits from GitHub)
pip install -e .
pip install -e ".[notebooks]"   # if you need Jupyter

# 4. Get data (NOT in this repo — see docs/SETUP.md)
```

For full setup including dataset and model checkpoint locations, see [`docs/SETUP.md`](docs/SETUP.md).

> **First time on a new machine?** The scripts currently contain hardcoded paths from the
> original dev machine. Read [`docs/MIGRATION.md`](docs/MIGRATION.md) — it lists every
> file/line to change and proposes a `config.py` pattern. Drop it into your local Claude
> and it can do the port for you in one pass.

## Pipelines

### IGARSS paper (4 classes)
```bash
cd experiments/igarss_paper
python 00_create_harder_dataset.py
python 01_benchmark_models.py
python 02_classify_image.py
python 03_clustering_analysis.py
python 04_generate_figures.py
```

### Journal extension (5 classes, with cafe)
```bash
cd experiments/igarss_2
python 01_create_dataset.py
python 02_benchmark_models.py
python 03_classify_image.py
python 04_clustering_analysis.py
python 06_generate_paper_figures.py
python 07_generate_attention_figure.py
python 08_ablation_attention.py
```

## What is and isn't versioned

**In git:** notebooks, scripts, READMEs, dataset metadata JSONs.

**Not in git** (too big or regeneratable):
- Raw imagery (Planet NICFI .tif) — transfer via external HD
- Trained model checkpoints — regenerate via `02_benchmark_models.py` or transfer
- `results/` outputs (figures, confusion matrices, classification maps)
- LaTeX manuscripts and figures — kept separately for now

## Dependencies

- [`sits`](https://github.com/osmarluiz/sits) — toolkit (clustering, classification, annotation modules)
- PyTorch, tsai, rasterio, scikit-learn, matplotlib, scipy
