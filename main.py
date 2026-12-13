"""Part 5: run every experiment, then save tables and figures to results/."""
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ga_attack
import gp_attack
from data import EPS, SEED, load, pick_attack_samples
from models import QueryCounter, baseline, ensemble

OUT = "results"
SEEDS = range(SEED, SEED + 5)  # every attack is repeated with each seed


def metrics(model, X, X_adv, y):
    adv_acc = float((model.predict(X_adv) == y).mean())
    d = X_adv - X
    return {
        "adv_acc": adv_acc,
        "asr": 1 - adv_acc,  # every eval image starts out correctly classified
        "linf": float(np.abs(d).max(1).mean()),
        "l2": float(np.linalg.norm(d, axis=1).mean()),
    }


def average(runs):
    """Mean over seeds, plus the seed-to-seed std of the attack success rate."""
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    return {**out, "asr_std": float(np.std([r["asr"] for r in runs]))}


def plot_examples(X, y, advs, model):
    """Rows: original, then adversarial + difference for each attack."""
    n = 6
    rows = [("original", X, "gray")]
    for name, Xa in advs.items():
        rows += [(name, Xa, "gray"), (f"{name} diff", Xa - X, "bwr")]
    fig, ax = plt.subplots(len(rows), n, figsize=(n * 1.4, len(rows) * 1.55))
    for r, (name, imgs, cmap) in enumerate(rows):
        pred = model.predict(imgs) if cmap == "gray" else None
        lim = (0, 1) if cmap == "gray" else (-EPS, EPS)
        for i in range(n):
            a = ax[r, i]
            a.imshow(imgs[i].reshape(8, 8), cmap=cmap, vmin=lim[0], vmax=lim[1])
            a.set_xticks([]), a.set_yticks([])
            if pred is not None:
                a.set_title(f"pred {pred[i]}", fontsize=8,
                            color="black" if pred[i] == y[i] else "red")
        ax[r, 0].set_ylabel(name, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/examples.png", dpi=150)
    plt.close(fig)


def plot_asr(results):
    attacks, targets = ["Random", "GA", "GP"], ["baseline", "ensemble"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for j, (t, c) in enumerate(zip(targets, ["#3b6fb6", "#e08a3c"])):
        vals = [100 * results[f"{a} vs {t}"]["asr"] for a in attacks]
        err = [100 * results[f"{a} vs {t}"]["asr_std"] for a in attacks]
        bars = ax.bar(np.arange(3) + (j - 0.5) * 0.38, vals, 0.36, label=t, color=c,
                      yerr=err, capsize=3, ecolor="#555")
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8)
    ax.set_xticks(range(3), attacks)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Attack success rate (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Attacked model", frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/attack_success.png", dpi=150)
    plt.close(fig)


def plot_gp(histories):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for (t, h), c in zip(histories.items(), ["#3b6fb6", "#e08a3c"]):
        ax.plot(h, label=t, color=c)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best GP fitness")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Attacked model", frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/gp_fitness.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    Xtr, Xte, ytr, yte = load()
    base, ens = baseline().fit(Xtr, ytr), ensemble().fit(Xtr, ytr)
    members = ens.named_estimators_
    clean = {"baseline": base.score(Xte, yte), "ensemble": ens.score(Xte, yte),
             **{f"member {n}": m.score(Xte, yte) for n, m in members.items()}}

    s = pick_attack_samples([base, ens, *members.values()], Xte, yte)
    X, y = Xte[s["eval"]], yte[s["eval"]]
    Xev, yev = Xte[s["evolve"]], yte[s["evolve"]]

    results, programs, histories = {}, {}, {}
    targets = {"baseline": base, "ensemble": ens,
               **{n: m for n, m in members.items() if n != "mlp"}}  # mlp == baseline
    crafted = {"GA": [], "GP": []}  # adversarial images made against the baseline
    for tname, target in targets.items():
        runs, best = {"Random": [], "GA": [], "GP": []}, None
        for seed in SEEDS:
            # Control: one random +-EPS noise pattern per image, no search
            noise = np.random.default_rng(seed).choice([-EPS, EPS], X.shape)
            runs["Random"].append({**metrics(target, X, np.clip(X + noise, 0, 1), y),
                                   "queries": 0, "sec": 0.0})

            # GA: a separate search for every eval image
            q, t0, rng = QueryCounter(target), time.time(), np.random.default_rng(seed)
            Xga = np.array([ga_attack.attack(q, xi, yi, rng) for xi, yi in zip(X, y)])
            runs["GA"].append({**metrics(target, X, Xga, y),
                               "queries": q.queries, "sec": time.time() - t0})

            # GP: evolve one program on the evolve images, apply it to the eval images
            q, t0, rng = QueryCounter(target), time.time(), np.random.default_rng(seed)
            prog, hist = gp_attack.evolve(q, Xev, yev, rng)
            Xgp = gp_attack.apply(prog, X)
            runs["GP"].append({**metrics(target, X, Xgp, y),
                               "queries": q.queries, "sec": time.time() - t0})
            if best is None or hist[-1] > best[1][-1]:  # chosen on evolve images only
                best = (prog, hist)
            if tname == "baseline":
                crafted["GA"].append(Xga)
                crafted["GP"].append(Xgp)

        for a, r in runs.items():
            results[f"{a} vs {tname}"] = average(r)
        prog, hist = best
        programs[tname] = {
            "program": gp_attack.to_str(prog), "size": gp_attack.size(prog),
            "evolve_asr": metrics(target, Xev, gp_attack.apply(prog, Xev), yev)["asr"],
            "eval_asr": metrics(target, X, gp_attack.apply(prog, X), y)["asr"]}
        if tname in ("baseline", "ensemble"):
            histories[tname] = hist

    # Transfer: images crafted against the baseline, shown to every model
    transfer = {a: {n: float(np.mean([metrics(m, X, Xa, y)["asr"] for Xa in sets]))
                    for n, m in targets.items()} for a, sets in crafted.items()}

    print("Clean accuracy (full test set)")
    for k, v in clean.items():
        print(f"  {k:12s} {v:.3f}")
    print(f"\nAttacks ({len(X)} shared eval images, mean of {len(SEEDS)} seeds)")
    for k, v in results.items():
        print(f"  {k:20s} adv_acc={v['adv_acc']:.2f} ASR={v['asr']:.2f}+-{v['asr_std']:.2f} Linf={v['linf']:.3f} "
              f"L2={v['l2']:.2f} queries={v['queries']:.0f} sec={v['sec']:.1f}")
    print("\nTransfer ASR (crafted on baseline)")
    for a, v in transfer.items():
        print(f"  {a}: " + "  ".join(f"{n}={x:.2f}" for n, x in v.items()))
    print("\nBest GP programs")
    for t, p in programs.items():
        print(f"  vs {t}: {p['program']}  (size {p['size']}, ASR evolve {p['evolve_asr']:.2f}, eval {p['eval_asr']:.2f})")

    with open(f"{OUT}/results.json", "w") as f:
        json.dump({"clean": clean, "attacks": results, "transfer": transfer,
                   "programs": programs}, f, indent=2)
    plot_examples(X, y, {a: sets[0] for a, sets in crafted.items()}, base)
    plot_asr(results)
    plot_gp(histories)


if __name__ == "__main__":
    main()
