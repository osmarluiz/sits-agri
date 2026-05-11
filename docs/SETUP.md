# Setup guide

Instructions for setting up `sits-agri` on a new machine to continue the IGARSS work.

## 1. Clone the repos

```bash
# Main paper repo
git clone https://github.com/osmarluiz/sits-agri.git

# Optional: clone sits too if you want editable installs / to modify the toolkit
git clone https://github.com/osmarluiz/sits.git
```

## 2. Python environment

The project was developed with Python 3.10 on Windows (RTX 4090, CUDA 12.4, PyTorch 2.6.0).

```bash
conda create -n sits-agri python=3.10 -y
conda activate sits-agri

# Install PyTorch with CUDA matching your hardware FIRST
# (see https://pytorch.org/get-started/locally/)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Then install sits-agri (this pulls sits as a dependency)
cd sits-agri
pip install -e .

# For notebooks
pip install -e ".[notebooks]"
```

**Editable sits (if developing both):**
```bash
pip uninstall sits -y
pip install -e ../sits
```

## 3. Data files (transferred via external HD or cloud)

These files are **not** in the repo. Copy them from the external HD to the locations below.

### Source imagery
| File | Path | Size | Description |
|------|------|------|-------------|
| Planet NICFI stack | `data/Plant23_ciclo/` | several GB | 48 bands (12 timesteps × 4 bands BGRNIR) |
| Classification mask | `sessions/igarss/training/exp_v1/inference/classificacao.tif` | ~3 GB | Output of trained classifier on full image |

### Annotated datasets
| File | Path | Description |
|------|------|-------------|
| 4-class dataset (IGARSS) | `sessions/igarss/annotation/dataset_4classes.npz` | 2198 samples, harder version with noise |
| 5-class dataset (Journal) | `experiments/igarss_2/dataset_5classes.npz` | 5000 samples, adds `cafe` class |

The metadata JSONs (`dataset_5classes_metadata.json`) are versioned and describe the class mapping.

### Trained checkpoints (optional, can be regenerated)
| Path | Description |
|------|-------------|
| `experiments/igarss_paper/results/models/` | 8 benchmark models (~5 GB total) |
| `experiments/igarss_2/results/models/` | Extended benchmark + attention models |

Regenerating from scratch: `01_benchmark_models.py` takes ~6 hours on an RTX 4090.

## 4. Verify the install

```python
import sits
from sits.classification import ExperimentManager
from sits.clustering import DTCAutoencoderWithAttention, pretrain_autoencoder
print("OK")
```

## 5. Run the IGARSS pipeline (smoke test)

```bash
cd experiments/igarss_paper
python 00_create_harder_dataset.py     # builds dataset from raw annotations
python 01_benchmark_models.py          # ~6h on RTX 4090
python 02_classify_image.py            # applies best model to full image
python 03_clustering_analysis.py       # DTC clustering per class
python 04_generate_figures.py          # paper figures
```

Outputs go to `experiments/igarss_paper/results/` (not versioned).

## Troubleshooting

- **`No module named 'sits'`** — `pip install -e .` failed to pull sits. Try `pip install git+https://github.com/osmarluiz/sits.git` manually.
- **NaN losses on `tst`, `tst_plus`, `transformer_*`** — these models are AMP-incompatible. Already handled in the experiment scripts. If you see this elsewhere, disable mixed precision for those models.
- **OOM on full-image inference** — use the chunked predictor (`predict_image_chunked`) instead of `predict_image`.

## Contact

Osmar Luiz — osmarlfcarvalho@gmail.com
