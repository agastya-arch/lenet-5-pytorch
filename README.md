# LeNet-5: An Empirical Study of Dropout Probability and Placement

## 1. Overview

This experiment investigates the effectiveness of dropout regularisation in an original-style PyTorch implementation of LeNet-5 on Fashion-MNIST. Unlike modern CNN implementations that use a trainable linear classification head, this implementation retains partial connectivity in C3, trainable subsampling, scaled tanh activations and a fixed radial basis function (RBF) classifier.

The study examines whether dropout improves classification accuracy, reduces the generalisation gap, and whether its placement influences performance.

**Experimental scope:** 25 training runs, consisting of four exploratory unseeded runs and 21 seeded runs across seven configurations.

## 2. Research questions and hypotheses

1. Does dropout improve test accuracy and reduce the generalisation gap in LeNet-5?
2. How does increasing the dropout probability affect performance?
3. Does removing dropout immediately after F6 improve performance relative to applying dropout after both C5 and F6?

The initial expectation was that dropout might improve generalisation. After the initial experiments showed a reduction in test accuracy, the hypothesis was refined: dropout immediately before the fixed RBF classifier might interfere with its input representation. A C5-only configuration was subsequently tested to investigate this possibility.

## 3. Experimental configuration

| Parameter | Setting |
|---|---|
| Dataset | Fashion-MNIST |
| Input | 32 × 32, single channel |
| Training / test dataset size | 60,000 / 10,000 images (standard dataset splits) |
| Epochs | 20 |
| Optimiser | SGD |
| Learning rate | 0.01 |
| Activation | Scaled tanh |
| C3 connectivity | Partial connectivity |
| Subsampling | Trainable subsampling |
| Output classifier | Fixed RBF reference vectors |
| Dropout probabilities | 0.0, 0.2, 0.3, 0.5 |
| Controlled seeds | 42, 43, 44 |
| Framework | PyTorch |
| Hardware | Intel Core i5 and Intel Core Ultra 7 (CPU) |

The original digit-based RBF reference vectors were retained as fixed class prototypes for Fashion-MNIST. The class indices remain 0–9, although their semantic meanings differ from MNIST. The batch size, exact preprocessing, software versions and baseline commit are not recorded in the supplied experimental log; consult the original notebook for these details when reproducing the study.

### Configurations

| Configuration | After C5 | After F6 | Seeded runs |
|---|---:|---:|---:|
| Baseline | 0 | 0 | 3 |
| Dual dropout | 0.2 | 0.2 | 3 |
| Dual dropout | 0.3 | 0.3 | 3 |
| Dual dropout | 0.5 | 0.5 | 3 |
| C5-only dropout | 0.2 | 0 | 3 |
| C5-only dropout | 0.3 | 0 | 3 |
| C5-only dropout | 0.5 | 0 | 3 |

Four additional unseeded exploratory runs covered the baseline and the three dual-dropout probabilities. The seeded baseline is shared between the two placement comparisons; it was not retrained separately for C5-only dropout.

## 4. Reproduction instructions

Start from the original LeNet-5 notebook in this repository. Preserve its architecture, training loss, batch size and preprocessing unless explicitly modified below.

1. Replace both the training and test `datasets.MNIST` constructors with `datasets.FashionMNIST`, retaining the original input transformation.
2. Add the following module to the model's constructor, varying `p` between runs:

```python
self.drop = nn.Dropout(p)
```

3. Modify the C5/F6 portion of the forward pass as follows. These snippets use the existing layer names; all earlier layers remain unchanged.

**Dual dropout (C5 + F6):**

```python
x = 1.7159 * torch.tanh((2/3) * self.c5(x))
x = self.drop(x)
x = torch.flatten(x, 1)
x = 1.7159 * torch.tanh((2/3) * self.f6(x))
x = self.drop(x)
x = squared_distances(x, self.references)
return x
```

**C5-only dropout:**

```python
x = 1.7159 * torch.tanh((2/3) * self.c5(x))
x = self.drop(x)
x = torch.flatten(x, 1)
x = 1.7159 * torch.tanh((2/3) * self.f6(x))
x = squared_distances(x, self.references)
return x
```

4. For seeded runs, reset the PyTorch seed before creating a fresh model (and before other random operations, following the same execution order for each configuration):

```python
torch.manual_seed(42)  # Repeat with 43 and 44
```

5. Train for 20 epochs using SGD with a learning rate of 0.01. Ensure the model is in training mode (`model.train()`).
6. Evaluate training and test accuracy with `model.eval()` and `torch.no_grad()`. As the classifier returns squared distances, use `torch.argmin(output, dim=1)` rather than `argmax` to obtain predictions.
7. Record results for each configuration. The original Matplotlib prediction-visualisation cell was removed; it is not needed for accuracy evaluation.

For the baseline, omit dropout or use `p = 0.0`. For the unseeded exploratory runs, omit explicit seeding and start with a fresh kernel/model. The original study used PyTorch manual seeds; independently seeding the data-loader generator would be an additional improvement for future experiments, not a confirmed feature of these runs.

## 5. Evaluation metrics

- **Training accuracy:** Percentage of training examples classified correctly, evaluated with dropout disabled.
- **Testing accuracy:** Percentage of unseen test examples classified correctly.
- **Generalisation gap:** Training accuracy minus testing accuracy, expressed in percentage points (pp).
- **Mean and sample standard deviation:** Calculated across seeds 42, 43 and 44. The unseeded exploratory runs are excluded from these aggregate statistics.

A smaller generalisation gap alone is not evidence of better classification performance: both training and test accuracy can decrease together.

## 6. Raw experimental results

### 6.1 Exploratory runs — no fixed seed, dropout after C5 and F6

| Dropout | Training accuracy (%) | Test accuracy (%) | Gap (pp) |
|---:|---:|---:|---:|
| 0.0 | 92.74 | 89.15 | 3.590 |
| 0.2 | 88.97 | 87.82 | 1.150 |
| 0.3 | 88.125 | 86.86 | 1.265 |
| 0.5 | 86.60 | 85.40 | 1.200 |

**Data note:** The handwritten log lists 88.60% training accuracy at p = 0.5, while the originally reported value is 86.60%. The latter agrees with the recorded 1.20 pp gap and is used here. Verify against the original run if available.

### 6.2 Seeded runs — baseline and dropout after C5 and F6

| Seed | Dropout | Training accuracy (%) | Test accuracy (%) | Gap (pp) |
|---:|---:|---:|---:|---:|
| 42 | 0.0 | 93.09 | 89.59 | 3.50 |
| 42 | 0.2 | 90.00 | 88.36 | 1.64 |
| 42 | 0.3 | 87.41 | 85.89 | 1.52 |
| 42 | 0.5 | 85.92 | 85.25 | 0.67 |
| 43 | 0.0 | 90.28 | 87.62 | 2.66 |
| 43 | 0.2 | 90.00 | 88.51 | 1.49 |
| 43 | 0.3 | 86.86 | 86.01 | 0.85 |
| 43 | 0.5 | 85.63 | 84.70 | 0.93 |
| 44 | 0.0 | 91.42 | 88.41 | 3.01 |
| 44 | 0.2 | 89.02 | 87.75 | 1.27 |
| 44 | 0.3 | 87.11 | 85.76 | 1.35 |
| 44 | 0.5 | 84.62 | 83.54 | 1.08 |

### 6.3 Seeded runs — dropout exclusively after C5

| Seed | Dropout | Training accuracy (%) | Test accuracy (%) | Gap (pp) |
|---:|---:|---:|---:|---:|
| 42 | 0.2 | 91.25 | 89.35 | 1.90 |
| 42 | 0.3 | 89.88 | 88.48 | 1.40 |
| 42 | 0.5 | 87.66 | 86.75 | 0.91 |
| 43 | 0.2 | 90.91 | 88.82 | 2.09 |
| 43 | 0.3 | 90.54 | 88.75 | 1.79 |
| 43 | 0.5 | 85.70 | 84.24 | 1.46 |
| 44 | 0.2 | 90.10 | 87.80 | 2.30 |
| 44 | 0.3 | 89.14 | 87.56 | 1.58 |
| 44 | 0.5 | 88.44 | 87.01 | 1.43 |

## 7. Aggregate results

All statistics below are based on the three seeded runs per configuration. The ± values represent sample standard deviations across runs, in percentage points, not confidence intervals.

| Placement | Dropout | Mean train accuracy (%) ± SD | Mean test accuracy (%) ± SD | Mean gap (pp) |
|---|---:|---:|---:|---:|
| None | 0.0 | 91.60 ± 1.41 | 88.54 ± 0.99 | 3.057 |
| C5 + F6 | 0.2 | 89.67 ± 0.57 | 88.21 ± 0.40 | 1.467 |
| C5 + F6 | 0.3 | 87.13 ± 0.28 | 85.89 ± 0.13 | 1.240 |
| C5 + F6 | 0.5 | 85.39 ± 0.68 | 84.50 ± 0.87 | 0.893 |
| C5 only | 0.2 | 90.75 ± 0.59 | **88.66 ± 0.79** | 2.097 |
| C5 only | 0.3 | 89.85 ± 0.70 | 88.26 ± 0.62 | 1.590 |
| C5 only | 0.5 | 87.27 ± 1.41 | 86.00 ± 1.53 | 1.267 |

### Effect of removing F6 dropout

Positive values indicate an increase in test accuracy when dropout is removed after F6 while retaining dropout after C5.

| Dropout | Seed 42 (pp) | Seed 43 (pp) | Seed 44 (pp) | Mean change (pp) |
|---:|---:|---:|---:|---:|
| 0.2 | +0.99 | +0.31 | +0.05 | +0.45 |
| 0.3 | +2.59 | +2.74 | +1.80 | +2.38 |
| 0.5 | +1.50 | −0.46 | +3.47 | +1.50 |

Changes are calculated before rounding aggregate values.

## 8. Observations and discussion

### 8.1 Dropout did not consistently improve test accuracy

The unseeded runs showed a monotonic reduction in training and test accuracy as dropout probability increased. The seeded dual-dropout averages followed the same trend. Relative to the no-dropout baseline, mean test accuracy decreased by 0.33 pp, 2.65 pp and 4.04 pp for dropout probabilities of 0.2, 0.3 and 0.5, respectively.

The trend was not universal at the individual-run level: with seed 43, dual dropout at p = 0.2 improved test accuracy from 87.62% to 88.51% (+0.89 pp). This illustrates why conclusions should not rely on a single initialisation.

### 8.2 A smaller generalisation gap did not necessarily mean better performance

Every tested dropout configuration had a smaller mean generalisation gap than the baseline. The smallest mean gap (0.893 pp) was achieved by dual dropout at p = 0.5, compared with 3.057 pp for the baseline. However, its mean test accuracy was also the lowest (84.50%).

The smaller gap therefore cannot, on its own, be interpreted as improved generalisation. The simultaneous decline in training and test accuracy is consistent with excessive regularisation or slower convergence within the fixed 20-epoch budget. The experiment does not distinguish these explanations conclusively.

### 8.3 Dropout placement influenced classification performance

Removing F6 dropout improved test accuracy in eight of the nine seed-matched comparisons, and improved mean test accuracy at every tested probability. The largest mean recovery occurred at p = 0.3 (+2.38 pp). The only exception was seed 43 at p = 0.5, where C5-only dropout reduced test accuracy by 0.46 pp relative to dual dropout.

C5-only dropout also produced a larger mean generalisation gap than dual dropout at each probability, while achieving higher mean test accuracy. This demonstrates a trade-off between the observed gap and classification performance.

### 8.4 Moderate C5-only dropout was the strongest observed dropout configuration

C5-only dropout at p = 0.2 achieved a mean test accuracy of 88.66%, compared with 88.54% for the baseline (+0.12 pp). Its mean generalisation gap decreased from 3.057 pp to 2.097 pp, a relative reduction of approximately 31.4%.

However, this configuration outperformed the corresponding baseline in only one of three seeded comparisons. The small average improvement and limited number of seeds do not establish a reliable accuracy advantage. The appropriate interpretation is comparable observed test accuracy with a smaller mean generalisation gap.

### 8.5 Variability across seeds

Dual dropout at p = 0.2 had a test accuracy sample standard deviation of 0.40 pp, compared with 0.99 pp for the baseline. C5-only dropout at p = 0.5, on the other hand, had a larger standard deviation of 1.53 pp. Dropout therefore did not uniformly reduce observed variability. With only three seeds per configuration, these estimates are descriptive rather than strong evidence of differences in stability.

### 8.6 Possible interaction between F6 dropout and the RBF classifier

The F6 layer generates an 84-dimensional representation that is compared with fixed class reference vectors using squared Euclidean distances:

```text
d_j = sum_i (x_i - r_ji)^2
```

During training, inverted dropout randomly zeros F6 activations and scales the surviving ones by `1 / (1 - p)`. At probabilities 0.2, 0.3 and 0.5, the expected numbers of masked F6 activations are 16.8, 25.2 and 42, respectively.

Applying dropout immediately before the fixed RBF classifier therefore perturbs the representation used for distance-based classification. Because the reference vectors are fixed, they cannot adapt directly to those perturbations, although preceding trainable layers can adapt. This may help explain why removing F6 dropout recovered accuracy.

This is a plausible architectural explanation, not a demonstrated mechanism. Removing the second dropout operation also reduces the total amount of regularisation. The experiment did not include an F6-only configuration or a trainable classification-head comparison, so the RBF-specific explanation remains a hypothesis.

## 9. Limitations

- Only three controlled seeds were tested per configuration; no formal statistical significance is claimed.
- All experiments used Fashion-MNIST and the particular original-style LeNet-5 implementation described here. Results should not be generalised to all architectures or datasets.
- Training was limited to 20 epochs. Dropout models may require a different training budget or learning rate to reach their best performance.
- Hardware changed between parts of the study. The effect on accuracy was not independently measured, and training speed was not compared.
- Matching PyTorch seeds controls initialisation when the execution order and setup are identical, but does not guarantee identical training sample order or exact determinism across configurations or hardware.
- The test split was used repeatedly to compare configurations during this exploratory study. The best observed configuration should not be interpreted as an independently validated model-selection result.
- F6-only dropout was not tested, so placement cannot be fully separated from total regularisation strength.
- Full epoch-wise training curves are not included in the recorded log, limiting conclusions about convergence dynamics.

## 10. Conclusion

This study found that dropout was not consistently beneficial for classification accuracy in the tested RBF-based LeNet-5 architecture. Applying dropout after both C5 and F6 reduced mean test accuracy at all tested probabilities relative to the no-dropout baseline, with larger penalties at higher probabilities. Removing dropout after F6 improved mean test accuracy at every tested probability and improved eight of nine individual comparisons.

Moderate dropout applied exclusively after C5 (p = 0.2) achieved the highest observed mean test accuracy among the tested configurations (88.66%), marginally above the baseline (88.54%), while reducing the mean generalisation gap by approximately 31.4%. This small accuracy difference is insufficient to claim a reliable improvement.

The principal finding is that dropout probability and placement matter, and that reducing the generalisation gap does not necessarily improve predictive performance. Regularisation should be selected with consideration of model capacity, the classification head, dataset and training budget rather than assumed to be universally beneficial.

## 11. Potential future work

If the study is extended, an F6-only dropout configuration, longer training budgets, independently seeded data loaders and a separate validation split could help distinguish the effects of placement, regularisation strength and convergence. Comparing fixed RBF and trainable linear heads could further investigate whether the observed placement effect is specific to the RBF-based architecture.
