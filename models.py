"""Part 1 baseline + Part 4 ensemble."""
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from data import SEED


def baseline():
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=SEED)


def ensemble_members():
    return [
        ("mlp", baseline()),
        ("lr", LogisticRegression(max_iter=1000)),
        ("svc", SVC(probability=True, random_state=SEED)),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=SEED)),
    ]


def ensemble():
    return VotingClassifier(ensemble_members(), voting="soft")


class QueryCounter:
    """Wraps a model and counts predict_proba calls (one query per image)."""

    def __init__(self, model):
        self.model, self.queries = model, 0

    def predict_proba(self, X):
        self.queries += len(X)
        return self.model.predict_proba(X)
