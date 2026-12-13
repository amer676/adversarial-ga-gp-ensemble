# Adversarial Attacks and Robustness Evaluation (Project A)

How easily can small image changes fool a digit classifier, and does an ensemble help?
Attacks are found with a Genetic Algorithm (GA) and Genetic Programming (GP), both black-box:
they only see the model's output probabilities.

## Run

```
pip install -r requirements.txt
python main.py
```

Takes about 2.5 minutes on a laptop CPU; no GPU is needed. Tables are printed, and figures and
`results.json` are saved to `results/`.

| File | Purpose |
|---|---|
| `data.py` | Dataset, 70/30 split, fixed evaluation images, perturbation limit |
| `models.py` | Baseline classifier, ensemble, query counter |
| `ga_attack.py` | GA attack |
| `gp_attack.py` | GP attack |
| `main.py` | All experiments, tables and figures |

## Setup

**Dataset.** scikit-learn `digits`: 1,797 grayscale 8x8 images in 10 classes, from the UCI Optical
Recognition of Handwritten Digits set [1, 2]. It is a standard image-classification task, and at
64 pixels an evolutionary search over every pixel is practical and repeatable on a CPU.

**Baseline.** A neural network (MLP) with one hidden layer of 64 units.

**Ensemble.** Soft voting (average of predicted probabilities) over the same MLP, logistic
regression (LR), a support vector machine (SVC) and a random forest (RF). Soft voting uses each
model's confidence, and the four model types tend to make different mistakes.

**Fair comparison.** All attacks are scored on the same 50 test images, which every model
classifies correctly. GP programs are evolved on 50 other test images. No pixel may change by more
than 0.2 (pixels range from 0 to 1). Each attack is repeated with seeds 42-46. A random-noise
control shows what the same limit achieves with no search.

| | GA | GP |
|---|---|---|
| Individual | 64 numbers: the change to each pixel | Tree of image operations |
| Building blocks | - | Terminals: `X` (image), `noise0-2`. Functions: `shift_l/r/u/d`, `blur`, `invert`, `brighten`, `blend`, `max` |
| Fitness | log-margin + 1 if misclassified - 0.5 x L2 size | success rate on 50 images - 0.002 x program size |
| Selection | Tournament of 3, best 2 kept | Tournament of 3, best 1 kept |
| Crossover | Uniform, per pixel | Subtree swap (70%) |
| Mutation | Gaussian noise (std 0.05) on 10% of pixels | Subtree replacement (20%) |
| Population x generations | 40 x 50, stops at first success | 30 x 20 |
| Size limit | Each gene within +-0.2 | Initial depth 4, at most 25 nodes |

The log-margin is `log(best wrong-class probability) - log(true-class probability)`. An earlier
version used `1 - p_true`, which is almost zero for every candidate when the MLP is nearly 100%
confident. The search stalled and reached only 76% success against the baseline.

## Results

Clean accuracy on the full 540-image test set: baseline 97.8%, ensemble 98.3%, LR 96.7%,
SVC 98.9%, RF 96.5%.

**Direct attacks** (mean of 5 seeds; success = share of the 50 images misclassified)

| Attacked model | Random success | GA success | GP success | GA adv. accuracy | GP adv. accuracy | GA queries |
|---|---|---|---|---|---|---|
| Baseline (MLP) | 13% | 100% | 30% | 0% | 70% | 14,488 |
| **Ensemble** | 7% | 94% | 12% | 6% | 88% | 25,872 |
| LR | 5% | 96% | 12% | 4% | 88% | 22,344 |
| SVC | 2% | 48% | 6% | 52% | 94% | 33,288 |
| RF | 11% | 96% | 36% | 4% | 64% | 15,552 |

GP always uses 31,500 queries to evolve, then none to attack new images. Success rates vary by at
most 5 percentage points (standard deviation) between seeds.

| Against the baseline | L-infinity | L2 | Time per run |
|---|---|---|---|
| GA | 0.199 | 0.87 | 0.3 s |
| GP | 0.200 | 1.48 | 0.1 s |

**Transfer** (images made to fool the baseline, shown to other models)

| | Baseline | Ensemble | LR | SVC | RF |
|---|---|---|---|---|---|
| GA images | 100% | 17% | 21% | 2% | 25% |
| GP images | 30% | 15% | 10% | 3% | 19% |

![Attack success](results/attack_success.png)
![Examples](results/examples.png)
![GP fitness](results/gp_fitness.png)

**Best GP program against the baseline** (36% success on the evaluation images):

```
invert(shift_d(shift_r(blend(noise2, shift_d(noise1)))))
```

It averages two noise patterns, shifts and inverts the result, and pulls every image toward that
mostly gray pattern as far as the 0.2 limit allows. The background gets lighter and the digit gets
darker, so contrast drops.

## Findings

- **GA is the much stronger attack.** It searches separately for each image. GP has to find one
  program that works on all of them.
- **The ensemble helps clearly against transferred attacks** (GA success falls from 100% to 17%)
  and against GP (30% to 12%).
- **The ensemble helps little against a direct GA attack** (100% to 94%), although the attacker
  needs about 1.8x as many queries.
- **The ensemble is not the most robust model.** The SVC alone resists every attack better;
  averaging it with weaker models dilutes that.

## Limitations

- Images are only 8x8, so a 0.2 change is visible. Results may not carry over to larger images.
- With 50 evaluation images, one image is 2 percentage points; small gaps are not meaningful.
- GP against the ensemble (12%) is only slightly better than random noise (7%).
- No defence designed for robustness, such as adversarial training, was tested.

## References

1. E. Alpaydin, C. Kaynak. *Optical Recognition of Handwritten Digits*. UCI Machine Learning Repository, 1998.
2. F. Pedregosa et al. *Scikit-learn: Machine Learning in Python*. JMLR 12, 2011.
3. C. Szegedy et al. *Intriguing Properties of Neural Networks*. ICLR, 2014. (adversarial examples)
4. N. Carlini, D. Wagner. *Towards Evaluating the Robustness of Neural Networks*. IEEE S&P, 2017. (margin-based objectives)
5. M. Alzantot et al. *GenAttack: Practical Black-box Attacks with Gradient-Free Optimization*. GECCO, 2019.
6. J. Koza. *Genetic Programming*. MIT Press, 1992.
