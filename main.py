"""Part 5: run everything and report metrics + example figure."""
import time

import matplotlib.pyplot as plt
import numpy as np

import ga_attack
import gp_attack
from data import load, pick_attack_samples
from models import QueryCounter, baseline, ensemble


def metrics(model, X, X_adv, y):
    adv_pred = model.predict(X_adv)
    d = X_adv - X
    return {
        "adv_acc": (adv_pred == y).mean(),
        "ASR": (adv_pred != y).mean(),
        "Linf": np.abs(d).max(1).mean(),
        "L2": np.linalg.norm(d, axis=1).mean(),
    }


def main():
    Xtr, Xte, ytr, yte = load()
    base, ens = baseline().fit(Xtr, ytr), ensemble().fit(Xtr, ytr)
    print(f"clean acc  baseline={base.score(Xte, yte):.3f}  ensemble={ens.score(Xte, yte):.3f}")
    for name, m in ens.named_estimators_.items():
        print(f"  member {name}: {m.score(Xte, yte):.3f}")

    s = pick_attack_samples(base, Xte, yte)
    results = {}
    for target_name, target in [("baseline", base), ("ensemble", ens)]:
        # GA: per-image attack on fixed samples
        q, t0 = QueryCounter(target), time.time()
        Xg, yg = Xte[s["ga"]], yte[s["ga"]]
        Xg_adv = np.array([ga_attack.attack(q, x, y) for x, y in zip(Xg, yg)])
        results[f"GA vs {target_name}"] = {**metrics(target, Xg, Xg_adv, yg),
                                          "queries": q.queries, "sec": time.time() - t0}
        # GP: evolve on gp_train, evaluate on unseen gp_test
        q, t0 = QueryCounter(target), time.time()
        prog = gp_attack.evolve(q, Xte[s["gp_train"]], yte[s["gp_train"]])
        Xp, yp = Xte[s["gp_test"]], yte[s["gp_test"]]
        Xp_adv = gp_attack.apply(prog, Xp)
        print(f"best GP program vs {target_name}: {gp_attack.to_str(prog)}")
        results[f"GP vs {target_name}"] = {**metrics(target, Xp, Xp_adv, yp),
                                          "queries": q.queries, "sec": time.time() - t0}
        if target_name == "baseline":
            # transfer: baseline-crafted adversarials evaluated on ensemble
            results["GA(base) -> ensemble"] = metrics(ens, Xg, Xg_adv, yg)
            results["GP(base) -> ensemble"] = metrics(ens, Xp, Xp_adv, yp)
            examples = (Xg, Xg_adv)

    for k, v in results.items():
        print(f"{k:24s}", "  ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                                    for a, b in v.items()))

    X, Xa = examples
    fig, ax = plt.subplots(3, 5, figsize=(8, 5))
    for i in range(5):
        for r, (img, t) in enumerate([(X[i], "orig"), (Xa[i], "adv"), (Xa[i] - X[i], "diff")]):
            ax[r, i].imshow(img.reshape(8, 8), cmap="gray" if r < 2 else "bwr")
            ax[r, i].set_title(t, fontsize=8); ax[r, i].axis("off")
    plt.tight_layout(); plt.savefig("examples.png")


if __name__ == "__main__":
    main()
