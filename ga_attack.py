"""Part 2: GA attack.

Chromosome: 64 real genes = per-pixel perturbation delta in [-EPS, EPS].
Fitness:    margin + BONUS*[misclassified] - LAMBDA*||delta||_2
            margin = log(best wrong-class prob) - log(true-class prob)
            The log matters: when the model is ~100% sure, 1 - p_true is ~0 for every
            candidate and the GA gets no signal. The log-margin still ranks them.
Selection:  tournament (k=3)   Crossover: uniform   Mutation: Gaussian + clip
Elitism:    top 2 kept each generation.
Stops at the first misclassification, to save model queries.
"""
import numpy as np

from data import EPS

POP, GENS, BONUS, LAMBDA, MUT_RATE, MUT_STD = 40, 50, 1.0, 0.5, 0.1, 0.05


def _fitness(model, x, y, pop):
    p = model.predict_proba(np.clip(x + pop, 0, 1))
    wrong = p.argmax(1) != y
    logp = np.log(p + 1e-30)
    margin = np.delete(logp, y, axis=1).max(1) - logp[:, y]
    return margin + BONUS * wrong - LAMBDA * np.linalg.norm(pop, axis=1), wrong


def attack(model, x, y, rng):
    pop = rng.uniform(-EPS, EPS, (POP, x.size))
    for gen in range(GENS):
        fit, wrong = _fitness(model, x, y, pop)
        if wrong.any() or gen == GENS - 1:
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
    return np.clip(x + pop[np.argmax(fit)], 0, 1)
