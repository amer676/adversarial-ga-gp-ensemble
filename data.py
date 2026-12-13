"""Part 1: dataset (sklearn digits, 8x8 grayscale, 10 classes) + fixed splits."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
EPS = 0.2  # L-inf perturbation limit (pixels scaled to [0, 1])


def load():
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    return train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)


def pick_attack_samples(models, X_test, y_test, n_eval=50, n_evolve=50):
    """Two disjoint, fixed sets of test images that ALL given models classify correctly.

    eval:   the images every attack is scored on (GA, GP and random noise alike)
    evolve: images used only to evolve the GP program
    """
    rng = np.random.default_rng(SEED)
    ok = np.all([m.predict(X_test) == y_test for m in models], axis=0)
    idx = rng.permutation(np.where(ok)[0])
    return {"eval": idx[:n_eval], "evolve": idx[n_eval : n_eval + n_evolve]}
