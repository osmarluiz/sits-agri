"""
IGARSS 2 - Create 5-class Dataset
==================================
Creates dataset with 5 classes:
- 1_ciclo, 2_ciclos, 3_ciclos (identical to igarss_1)
- cafe (separate class)
- background (6 classes, without cafe)
"""

import numpy as np
import json
from pathlib import Path
from datetime import datetime

# Paths
ORIGINAL_DATASET = Path("/mnt/d/sits/sessions/igarss/annotation/dataset.npz")
ORIGINAL_METADATA = Path("/mnt/d/sits/sessions/igarss/annotation/dataset_metadata.json")
OUTPUT_DIR = Path("/mnt/d/sits/experiments/igarss_2")

# Load original 10-class dataset
print("Loading original dataset...")
data = np.load(ORIGINAL_DATASET)
X = data['X']
y = data['y']

with open(ORIGINAL_METADATA) as f:
    metadata = json.load(f)

# Original class mapping
# 0: 1_ciclo, 1: 2_ciclos, 2: 3_ciclos
# 3: afloramento, 4: agua, 5: cafe, 6: campo1, 7: campo2, 8: mata_galeria, 9: savana

print(f"Original dataset: {X.shape[0]} samples")
print(f"Class distribution: {np.bincount(y)}")

# New 5-class mapping
# 0: 1_ciclo, 1: 2_ciclos, 2: 3_ciclos, 3: cafe, 4: background

# Get indices for each original class
idx_1ciclo = np.where(y == 0)[0]
idx_2ciclos = np.where(y == 1)[0]
idx_3ciclos = np.where(y == 2)[0]
idx_cafe = np.where(y == 5)[0]  # cafe was class 5

# Background classes (excluding cafe)
idx_afloramento = np.where(y == 3)[0]
idx_agua = np.where(y == 4)[0]
idx_campo1 = np.where(y == 6)[0]
idx_campo2 = np.where(y == 7)[0]
idx_mata_galeria = np.where(y == 8)[0]
idx_savana = np.where(y == 9)[0]

print(f"\nClass sizes:")
print(f"  1_ciclo: {len(idx_1ciclo)}")
print(f"  2_ciclos: {len(idx_2ciclos)}")
print(f"  3_ciclos: {len(idx_3ciclos)}")
print(f"  cafe: {len(idx_cafe)}")
print(f"  Background classes: afloramento={len(idx_afloramento)}, agua={len(idx_agua)}, "
      f"campo1={len(idx_campo1)}, campo2={len(idx_campo2)}, "
      f"mata_galeria={len(idx_mata_galeria)}, savana={len(idx_savana)}")

# Create balanced background (1000 samples from 6 classes)
# 167 from each of 4 classes, 166 from 2 classes = 1000
np.random.seed(42)

n_per_class = 1000 // 6  # 166
n_extra = 1000 % 6  # 4 extra samples needed

bg_indices = []
bg_composition = {}

for i, (name, idx) in enumerate([
    ('afloramento', idx_afloramento),
    ('agua', idx_agua),
    ('campo1', idx_campo1),
    ('campo2', idx_campo2),
    ('mata_galeria', idx_mata_galeria),
    ('savana', idx_savana)
]):
    n = n_per_class + (1 if i < n_extra else 0)
    selected = np.random.choice(idx, size=n, replace=False)
    bg_indices.extend(selected)
    bg_composition[name] = n
    print(f"  {name}: {n} samples")

bg_indices = np.array(bg_indices)
print(f"\nTotal background: {len(bg_indices)}")

# Combine all indices
all_indices = np.concatenate([
    idx_1ciclo,      # class 0
    idx_2ciclos,     # class 1
    idx_3ciclos,     # class 2
    idx_cafe,        # class 3
    bg_indices       # class 4
])

# Create new labels
new_y = np.concatenate([
    np.zeros(len(idx_1ciclo), dtype=int),
    np.ones(len(idx_2ciclos), dtype=int),
    np.full(len(idx_3ciclos), 2, dtype=int),
    np.full(len(idx_cafe), 3, dtype=int),
    np.full(len(bg_indices), 4, dtype=int)
])

# Extract X values
new_X = X[all_indices]

print(f"\nNew dataset:")
print(f"  X shape: {new_X.shape}")
print(f"  y shape: {new_y.shape}")
print(f"  Class distribution: {np.bincount(new_y)}")

# Shuffle
shuffle_idx = np.random.permutation(len(new_X))
new_X = new_X[shuffle_idx]
new_y = new_y[shuffle_idx]

# Save dataset
output_path = OUTPUT_DIR / "dataset_5classes.npz"
np.savez_compressed(output_path, X=new_X, y=new_y)
print(f"\nSaved: {output_path}")

# Save metadata
metadata_5class = {
    "source": "dataset.npz",
    "n_samples": len(new_X),
    "n_channels": 4,
    "n_timesteps": 12,
    "class_names": ["1_ciclo", "2_ciclos", "3_ciclos", "cafe", "background"],
    "class_mapping": {
        "1_ciclo": 0,
        "2_ciclos": 1,
        "3_ciclos": 2,
        "cafe": 3,
        "background": 4
    },
    "idx_to_name": {
        "0": "1_ciclo",
        "1": "2_ciclos",
        "2": "3_ciclos",
        "3": "cafe",
        "4": "background"
    },
    "background_composition": bg_composition,
    "statistics": {
        "1_ciclo": int(len(idx_1ciclo)),
        "2_ciclos": int(len(idx_2ciclos)),
        "3_ciclos": int(len(idx_3ciclos)),
        "cafe": int(len(idx_cafe)),
        "background": int(len(bg_indices))
    },
    "created": datetime.now().isoformat()
}

metadata_path = OUTPUT_DIR / "dataset_5classes_metadata.json"
with open(metadata_path, 'w') as f:
    json.dump(metadata_5class, f, indent=2)
print(f"Saved: {metadata_path}")

print("\nDone!")
