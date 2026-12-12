"""Part 2: GA attack.

Chromosome: 64 real genes = per-pixel perturbation delta in [-EPS, EPS].
Fitness:    (1 - p_true) + BONUS*[misclassified] - LAMBDA*||delta||_2
Selection:  tournament (k=3)   Crossover: uniform   Mutation: Gaussian + clip
Elitism:    top 2 kept each generation.
"""
import numpy as np

from data import EPS, SEED

POP, GENS, BONUS, LAMBDA, MUT_RATE, MUT_STD = 40, 50, 1.0, 0.05, 0.1, 0.05


def _fitness(model, x, y, pop):
    adv = np.clip(x + pop, 0, 1)
    p = model.predict_proba(adv)
    wrong = p.argmax(1) != y
    return (1 - p[:, y]) + BONUS * wrong - LAMBDA * np.linalg.norm(pop, axis=1), wrong


def attack(model, x, y, rng=None):
    rng = rng or np.random.default_rng(SEED)
    pop = rng.uniform(-EPS, EPS, (POP, x.size))
    for _ in range(GENS):
        fit, wrong = _fitness(model, x, y, pop)
        if wrong.any():
            break
        elite = pop[np.argsort(fit)[-2:]]
        children = []
        while len(children) < POP - 2:
            a, b = (pop[max(rng.choice(POP, 3), key=lambda i: fit[i])] for _ in range(2))
            child = np.where(rng.random(x.size) < 0.5, a, b)
            m = rng.random(x.size) < MUT_RATE
            child[m] += rng.normal(0, MUT_STD, m.sum())
            children.append(np.clip(child, -EPS, EPS))
        pop = np.vstack([elite, children])
    fit, _ = _fitness(model, x, y, pop)
    best = pop[np.argmax(fit)]
    return np.clip(x + best, 0, 1)
