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


def pick_attack_samples(model, X_test, y_test, n_ga=30, n_gp_train=30, n_gp_test=30):
    """Fixed set of correctly-classified test samples, shared by all attacks."""
    rng = np.random.default_rng(SEED)
    idx = np.where(model.predict(X_test) == y_test)[0]
    idx = rng.permutation(idx)[: n_ga + n_gp_train + n_gp_test]
    return {
        "ga": idx[:n_ga],
        "gp_train": idx[n_ga : n_ga + n_gp_train],
        "gp_test": idx[n_ga + n_gp_train :],
    }
