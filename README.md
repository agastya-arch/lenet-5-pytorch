# LeNet-5 — Experiment 2: Architectural Ablation Study on Fashion-MNIST

## Objective

To investigate the effects of modifying individual architectural components of LeNet-5 on classification accuracy, parameter count and training time.

## Experimental Setup

Seven configurations were evaluated by varying the following components:

- **C3 connectivity:** Dense or sparse connections
- **Pooling:** Original LeNet-5 pooling, average pooling or max pooling
- **Classifier:** Radial Basis Function (RBF) or Softmax
- **Random seed:** 42 for all experiments

## Reproducing the Experiments

### 1. Clone the Repository

```bash
git clone <REPOSITORY_URL>
cd <REPOSITORY_DIRECTORY>
```

### 2. Install Dependencies

```bash
pip install torch torchvision
```

### 3. Configure and Run Experiments

The implementation uses Python's `argparse` module to configure architectural components through command-line arguments.

**Available Arguments**

| Argument | Available Options | Default |
|:---|:---|:---|
| `--seed` | Integer | `42` |
| `--c3_type` | `sparse`, `dense` | `sparse` |
| `--pooling` | `original`, `avg`, `max` | `original` |
| `--classifier` | `rbf`, `softmax` | `rbf` |

**Example Commands**

| Configuration | Command |
|:---|:---|
| Default configuration | `python LeNET_5_PYTHON.py` |
| Dense C3 | `python LeNET_5_PYTHON.py --c3_type dense` |
| Max pooling | `python LeNET_5_PYTHON.py --pooling max` |
| Softmax classifier | `python LeNET_5_PYTHON.py --classifier softmax` |
| Custom configuration | `python LeNET_5_PYTHON.py --seed 42 --c3_type dense --pooling avg --classifier rbf` |

Arguments can be combined to evaluate different architectural configurations without modifying the source code.

### 4. Dataset

The experiments use the **Fashion-MNIST** dataset through `torchvision.datasets`. It consists of 28 × 28 grayscale images across 10 clothing categories.

The dataset is downloaded automatically through the implementation's data-loading pipeline.


## Experimental Results

| Experiment | C3 | Pooling | Classifier | Trainable Parameters | Training Accuracy | Testing Accuracy | Final Loss | Training Time (min) |
|---|---|---|---|---:|---:|---:|---:|---:|
| E1 | Dense | Original | RBF | 60,900 | 91.99% | **89.38%** | 5.892 | 5.74 |
| E2 | Dense | Average | RBF | 60,856 | 92.54% | 89.02% | 5.621 | **4.84** |
| E3 | Dense | Original | Softmax | 61,750 | 88.82% | 87.47% | 0.313 | 4.86 |
| E4 | Sparse | Average | RBF | 59,956 | 91.69% | 88.47% | 5.916 | 17.31 / 11.16 |
| E5 | Sparse | Max | RBF | 59,956 | **92.86%** | 88.70% | 4.804 | 12.35 |
| E6 | Sparse | Original | Softmax | 60,850 | 88.76% | 87.26% | 0.312 | 11.90 |
| E7 | Sparse | Average | Softmax | 60,806 | 87.74% | 86.45% | 0.342 | 11.00 |

E4 was executed twice. Both recorded training times are reported in chronological order.

## Conclusions

### 1. Dense connections trained faster than sparse connections

Contrary to expectations, configurations with dense C3 connectivity required considerably less training time than configurations with sparse connectivity.

Dense configurations took between 4.84 and 5.74 minutes, whereas sparse configurations took between 11.00 and 17.31 minutes.

### 2. Highest training accuracy

Experiment E5 achieved the highest training accuracy of **92.86%**, using sparse C3 connectivity, max pooling and an RBF classifier.

### 3. Highest testing accuracy

Experiment E1 achieved the highest testing accuracy of **89.38%**, using dense C3 connectivity, original LeNet-5 pooling and an RBF classifier.

Notably, both the highest training accuracy and the highest testing accuracy were achieved by configurations using RBF classifiers.

### 4. Fewer parameters did not imply shorter training time

A reduction in trainable parameters did not necessarily result in a reduction in training time. In matched comparisons, sparse configurations contained fewer parameters but required considerably more training time.

For example, E4 contained 900 fewer parameters than E2, yet took approximately 2.31 times as long to train in its second run.

This suggests that parameter count alone is not a reliable indicator of practical training time for these implementations.

### 5. Training time varied between repeated runs

Experiment E4 was executed twice:

- First run: 17.31 minutes
- Second run: 11.16 minutes

One possible explanation is reduced background process activity during the second run. However, this was not independently verified.

### 6. RBF consistently outperformed Softmax

Within the configurations tested, RBF classifiers consistently achieved higher training and testing accuracies than Softmax classifiers.

The same trend was observed in matched comparisons:

| Comparison | RBF Testing Accuracy | Softmax Testing Accuracy | Difference |
|---|---:|---:|---:|
| E1 vs E3 | 89.38% | 87.47% | +1.91 percentage points |
| E4 vs E7 | 88.47% | 86.45% | +2.02 percentage points |

## Limitations

- All experiments used a single random seed. Additional seeds would be required to assess the robustness of these findings.
- Training times may be influenced by system workload and implementation efficiency.
- Loss values should not be directly compared across classifiers if different objective functions were used.
- Only seven of the twelve possible architectural combinations were evaluated.
- The observations apply to the tested implementations and experimental conditions, rather than establishing universal architectural superiority.
- Fashion-MNIST dataset was used; MNIST dataset may give better accuracies.

## Summary

The experiment demonstrated that architectural modifications can affect accuracy and training time in different ways. In particular, reducing parameter count did not guarantee faster training, and the RBF-based configurations achieved better classification accuracies than the Softmax-based configurations under the tested conditions.
