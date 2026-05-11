"""
Create Harder Dataset for IGARSS Paper
======================================
Selects harder samples based on proximity to class boundaries.
NO synthetic data, NO noise - just sample selection.
"""

import json
import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from collections import Counter

# Paths
ANNOTATION_PATH = Path("/mnt/d/sits/sessions/igarss/annotation/dataset.json")
OUTPUT_PATH = Path("/mnt/d/sits/sessions/igarss/annotation/dataset_4classes_harder.npz")
METADATA_PATH = OUTPUT_PATH.with_suffix('.npz').with_name(OUTPUT_PATH.stem + '_metadata.json')

SEED = 42
N_SAMPLES_PER_CLASS = 1000

# Classes for 4-class problem
CYCLE_CLASSES = ['1_ciclo', '2_ciclos', '3_ciclos']
BACKGROUND_CLASSES = ['afloramento', 'agua', 'cafe', 'campo1', 'campo2', 'mata_galeria', 'savana']

CLASS_NAMES = ['1_ciclo', '2_ciclos', '3_ciclos', 'background']


def compute_difficulty_scores(X, y):
    """
    Compute difficulty score for each sample.
    Higher score = harder sample (closer to other class centroids).

    Uses distance-based scoring: ratio of distance to own centroid vs nearest other centroid.
    """
    # Compute NDVI for each sample
    # X shape: (n_samples, 4, 12) - channels are BGRNIR
    red = X[:, 2, :]  # Red band
    nir = X[:, 3, :]  # NIR band
    denom = nir + red
    denom[denom == 0] = 1e-10
    ndvi = (nir - red) / denom  # (n_samples, 12)

    # Compute class centroids
    n_classes = len(np.unique(y))
    centroids = []
    for c in range(n_classes):
        mask = y == c
        centroids.append(ndvi[mask].mean(axis=0))
    centroids = np.array(centroids)

    # For each sample, compute:
    # - distance to own centroid
    # - distance to nearest other centroid
    difficulty = np.zeros(len(X))

    for i in range(len(X)):
        sample_ndvi = ndvi[i]
        sample_class = y[i]

        # Distance to own centroid
        dist_own = np.linalg.norm(sample_ndvi - centroids[sample_class])

        # Distance to nearest other centroid
        dist_others = []
        for c in range(n_classes):
            if c != sample_class:
                dist_others.append(np.linalg.norm(sample_ndvi - centroids[c]))
        dist_nearest_other = min(dist_others)

        # Difficulty = dist_own / dist_nearest_other
        # Higher ratio = sample is far from own class and close to others = harder
        if dist_nearest_other > 0:
            difficulty[i] = dist_own / dist_nearest_other
        else:
            difficulty[i] = 0

    return difficulty


def load_and_prepare_data():
    """Load annotation data and prepare for 4-class problem."""
    with open(ANNOTATION_PATH, 'r') as f:
        data = json.load(f)

    samples = data['samples']
    print(f"Total samples in annotation: {len(samples)}")

    # Organize by class
    samples_by_class = {}
    for s in samples:
        cls = s['class']
        if cls not in samples_by_class:
            samples_by_class[cls] = []
        samples_by_class[cls].append(s)

    print(f"Classes: {list(samples_by_class.keys())}")

    return samples_by_class


def extract_features(samples):
    """Extract NDVI time series from samples."""
    X = []
    for s in samples:
        ts = np.array(s['ts']).reshape(12, 4)  # 12 timesteps, 4 bands (BGRNIR)
        # Transpose to (4, 12) - channels first
        X.append(ts.T)
    return np.array(X, dtype=np.float32)


def main():
    print("=" * 60)
    print("Creating Harder Dataset (Sample Selection Only)")
    print("=" * 60)

    rng = np.random.RandomState(SEED)

    # Load data
    samples_by_class = load_and_prepare_data()

    # Step 1: Create initial dataset with all samples
    print("\n[1/4] Extracting features for all samples...")

    all_X = []
    all_y = []
    all_samples = []

    # Cycle classes (0, 1, 2)
    for class_id, class_name in enumerate(CYCLE_CLASSES):
        samples = samples_by_class[class_name]
        X = extract_features(samples)
        all_X.append(X)
        all_y.extend([class_id] * len(X))
        all_samples.extend([(class_id, i) for i in range(len(samples))])
        print(f"  {class_name}: {len(samples)} samples")

    # Background (class 3) - mix of 7 classes
    bg_samples = []
    for bg_class in BACKGROUND_CLASSES:
        bg_samples.extend(samples_by_class[bg_class])

    X_bg = extract_features(bg_samples)
    all_X.append(X_bg)
    all_y.extend([3] * len(X_bg))
    all_samples.extend([(3, i) for i in range(len(bg_samples))])
    print(f"  background: {len(bg_samples)} samples (from 7 classes)")

    X_all = np.concatenate(all_X)
    y_all = np.array(all_y)

    print(f"\nTotal: {len(X_all)} samples")

    # Step 2: Compute difficulty scores
    print("\n[2/4] Computing difficulty scores...")
    difficulty = compute_difficulty_scores(X_all, y_all)

    print(f"  Difficulty range: {difficulty.min():.3f} - {difficulty.max():.3f}")
    print(f"  Mean difficulty: {difficulty.mean():.3f}")

    # Step 3: Select samples - mix of easy and hard
    print("\n[3/4] Selecting samples (prioritizing harder ones)...")

    final_X = []
    final_y = []

    for class_id in range(4):
        mask = y_all == class_id
        X_class = X_all[mask]
        diff_class = difficulty[mask]

        n_available = len(X_class)
        n_select = min(N_SAMPLES_PER_CLASS, n_available)

        # Sort by difficulty (descending) and select ONLY the hardest samples
        sorted_idx = np.argsort(diff_class)[::-1]  # hardest first
        selected_idx = sorted_idx[:n_select]

        n_hard = n_select
        n_easy = 0

        final_X.append(X_class[selected_idx])
        final_y.extend([class_id] * len(selected_idx))

        selected_diff = diff_class[selected_idx].mean()
        print(f"  {CLASS_NAMES[class_id]}: {len(selected_idx)} samples, mean difficulty = {selected_diff:.3f}")

    X_final = np.concatenate(final_X)
    y_final = np.array(final_y)

    # Shuffle
    shuffle_idx = rng.permutation(len(X_final))
    X_final = X_final[shuffle_idx]
    y_final = y_final[shuffle_idx]

    # Step 4: Save
    print(f"\n[4/4] Saving dataset...")
    print(f"  Final shape: {X_final.shape}")
    print(f"  Classes: {Counter(y_final)}")

    np.savez_compressed(OUTPUT_PATH, X=X_final, y=y_final)
    print(f"  Saved to: {OUTPUT_PATH}")

    # Metadata
    metadata = {
        "source": "dataset.json with 100% hardest samples selected",
        "method": "NDVI distance-based difficulty scoring",
        "n_samples": len(X_final),
        "hard_ratio": 1.0,
        "class_names": CLASS_NAMES,
        "statistics": {CLASS_NAMES[c]: int(np.sum(y_final == c)) for c in range(4)}
    }

    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"  Metadata saved to: {METADATA_PATH}")

    # Compare with previous dataset
    print("\n" + "=" * 60)
    print("Comparison with Previous Dataset")
    print("=" * 60)

    prev_data = np.load('/mnt/d/sits/sessions/igarss/annotation/dataset_4classes_hard.npz')
    prev_diff = compute_difficulty_scores(prev_data['X'], prev_data['y'])
    new_diff = compute_difficulty_scores(X_final, y_final)

    print(f"Previous dataset difficulty: {prev_diff.mean():.3f}")
    print(f"New dataset difficulty: {new_diff.mean():.3f}")
    print(f"Increase: {(new_diff.mean() - prev_diff.mean()) / prev_diff.mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
