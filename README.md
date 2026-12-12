# Project A: Adversarial ML with GA, GP and Ensembles

**Dataset:** scikit-learn `digits` (UCI Optical Recognition of Handwritten Digits, 1797 8x8 images, 10 classes).
It is built into sklearn, small enough that black-box evolutionary attacks run on a CPU, and it is a standard image-classification task.

**Run:** `pip install -r requirements.txt && python main.py`

| File | Part |
|---|---|
| `data.py` | 1: data, 70/30 split, fixed correctly-classified attack samples, EPS=0.2 (L-inf) |
| `models.py` | 1: baseline MLP; 4: soft-voting ensemble (MLP, LR, SVC, RF); query counter |
| `ga_attack.py` | 2: GA (delta chromosome, tournament, uniform crossover, Gaussian mutation, elitism) |
| `gp_attack.py` | 3: GP over image-op trees (7 unary + 2 binary ops); evolved on gp_train, tested on gp_test |
| `main.py` | 5: clean/adv accuracy, ASR, L-inf/L2, queries, time, transfer to ensemble, `examples.png` |

Seed = 42 everywhere. Hyperparameters are constants at the top of each file.

## Report TODO
- Justify the dataset and operators (see the docstrings)
- Paste the metrics table from `main.py` output, plus `examples.png`
- Explain the best GP program, and discuss whether the ensemble improves robustness
- Citations: Alpaydin & Kaynak (1998) UCI digits; scikit-learn (Pedregosa et al., 2011)
