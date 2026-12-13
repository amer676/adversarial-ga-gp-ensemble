"""Part 3: GP attack - evolve an image-transformation program (tree).

Terminals: X (the input image), noise0..2 (fixed random 8x8 patterns).
Functions (8x8 image ops): shift_l, shift_r, shift_u, shift_d, blur, invert,
                           brighten, blend(a, b), max(a, b).
Output is projected back into the EPS ball around X, so the limit is respected.
Fitness: attack success rate over the evolve images - SIZE_PEN * tree_size.
Size limit: initial depth <= MAX_DEPTH, and offspring above MAX_SIZE nodes are rejected.
Selection: tournament   Crossover: subtree swap   Mutation: subtree replace.
"""
import numpy as np

from data import EPS, SEED

POP, GENS, MAX_DEPTH, MAX_SIZE, SIZE_PEN = 30, 20, 4, 25, 0.002


def _img(a):
    return a.reshape(-1, 8, 8)


def _flat(a):
    return a.reshape(len(a), -1)


UNARY = {
    "shift_l": lambda a: _flat(np.roll(_img(a), -1, axis=2)),
    "shift_r": lambda a: _flat(np.roll(_img(a), 1, axis=2)),
    "shift_u": lambda a: _flat(np.roll(_img(a), -1, axis=1)),
    "shift_d": lambda a: _flat(np.roll(_img(a), 1, axis=1)),
    "blur": lambda a: _flat(sum(np.roll(np.roll(_img(a), i, 1), j, 2)
                                for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9),
    "invert": lambda a: 1 - a,
    "brighten": lambda a: np.clip(a + 0.2, 0, 1),
}
BINARY = {
    "blend": lambda a, b: (a + b) / 2,
    "max": lambda a, b: np.maximum(a, b),
}
_rng0 = np.random.default_rng(SEED)
CONSTS = {f"noise{i}": _rng0.uniform(0, 1, 64) for i in range(3)}
TERMINALS = ["X", *CONSTS]


def random_tree(rng, depth=0):
    if depth >= MAX_DEPTH or (depth > 0 and rng.random() < 0.3):
        return rng.choice(TERMINALS)
    if rng.random() < 0.6:
        return (rng.choice(list(UNARY)), random_tree(rng, depth + 1))
    return (rng.choice(list(BINARY)), random_tree(rng, depth + 1), random_tree(rng, depth + 1))


def run(tree, X):
    if isinstance(tree, str):
        return X if tree == "X" else np.broadcast_to(CONSTS[tree], X.shape)
    f, *args = tree
    vals = [run(a, X) for a in args]
    return (UNARY.get(f) or BINARY[f])(*vals)


def apply(tree, X):
    return np.clip(X + np.clip(run(tree, X) - X, -EPS, EPS), 0, 1)


def size(t):
    return 1 if isinstance(t, str) else 1 + sum(size(c) for c in t[1:])


def to_str(t):
    return t if isinstance(t, str) else f"{t[0]}({', '.join(to_str(c) for c in t[1:])})"


def _subtrees(t, path=()):
    yield path, t
    if not isinstance(t, str):
        for i, c in enumerate(t[1:], 1):
            yield from _subtrees(c, path + (i,))


def _replace(t, path, new):
    if not path:
        return new
    lst = list(t)
    lst[path[0]] = _replace(t[path[0]], path[1:], new)
    return tuple(lst)


def fitness(model, tree, X, y):
    return (model.predict_proba(apply(tree, X)).argmax(1) != y).mean() - SIZE_PEN * size(tree)


def evolve(model, X, y, rng):
    pop, history = [random_tree(rng) for _ in range(POP)], []
    for _ in range(GENS):
        fit = [fitness(model, t, X, y) for t in pop]
        history.append(float(max(fit)))
        nxt = [pop[int(np.argmax(fit))]]
        while len(nxt) < POP:
            a, b = (pop[max(rng.choice(POP, 3), key=lambda i: fit[i])] for _ in range(2))
            if rng.random() < 0.7:  # subtree crossover
                pa, _ = list(_subtrees(a))[rng.integers(size(a))]
                _, sb = list(_subtrees(b))[rng.integers(size(b))]
                a = _replace(a, pa, sb)
            if rng.random() < 0.2:  # subtree mutation
                pa, _ = list(_subtrees(a))[rng.integers(size(a))]
                a = _replace(a, pa, random_tree(rng, MAX_DEPTH - 2))
            if size(a) <= MAX_SIZE:
                nxt.append(a)
        pop = nxt
    fit = [fitness(model, t, X, y) for t in pop]
    history.append(float(max(fit)))
    return pop[int(np.argmax(fit))], history
