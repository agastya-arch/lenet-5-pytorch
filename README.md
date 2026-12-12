# LeNet-5: A PyTorch Reconstruction of the 1998 Architecture

I implemented the historical LeNet-5 handwritten digit classifier in PyTorch. Unlike many modern simplified versions, this implementation retains sparse C3 connectivity, trainable subsampling, scaled tanh, fixed Euclidean RBF outputs and a MAP-style objective.

**Recorded MNIST test accuracy: 98.93%** after 20 epochs. No trained checkpoint is included.

## Historical background

LeNet-5 was described by LeCun, Bottou, Bengio and Haffner in their 1998 paper *Gradient-Based Learning Applied to Document Recognition*. Its design combines local receptive fields, shared weights and spatial subsampling to recognize handwritten characters. This project reconstructs the architecture while using modern PyTorch operations and a simpler optimization procedure.

## Architecture

| Layer | Operation | Output (excluding batch) | Trainable parameters |
|---|---|---|---:|
| Input | Padded grayscale image | 1 × 32 × 32 | 0 |
| C1 | 5 × 5 convolution, scaled tanh | 6 × 28 × 28 | 156 |
| S2 | Trainable 2 × 2 subsampling | 6 × 14 × 14 | 12 |
| C3 | Sparse 5 × 5 convolution, scaled tanh | 16 × 10 × 10 | 1,516 |
| S4 | Trainable 2 × 2 subsampling | 16 × 5 × 5 | 32 |
| C5 | 5 × 5 convolution, scaled tanh | 120 × 1 × 1 | 48,120 |
| F6 | Fully connected, scaled tanh | 84 | 10,164 |
| RBF | Squared Euclidean distances | 10 | 0 |
| **Total** | | | **60,000** |

C1 extracts local features; S2 reduces spatial resolution; C3 combines selected feature maps; S4 reduces resolution again; C5 spans the entire 5 × 5 S4 map; F6 projects the resulting 120 features into an 84-dimensional representation. The output contains ten distance penalties, not logits from a learned linear classifier. The 840 reference values are fixed buffers, not trainable parameters.

### Sparse C3 connectivity

The following zero-indexed S2 channel groups correspond to C3 output maps 0–15, following Table I of the paper:

```text
012  123  234  345  045  015
0123 1234 2345 0345 0145 0125
0134 1245 0235 012345
```

Each output map uses a separate convolution over only its selected inputs. There are 60 map-to-map connections instead of 96 in a dense convolution. This gives 60 × 25 + 16 = 1,516 parameters, saving 900 relative to dense C3. The sparse structure also encourages different feature maps to combine different inputs.

### Trainable subsampling

For each feature map, a non-overlapping 2 × 2 average is multiplied by a learned scalar `a`, shifted by a learned bias `b` and passed through scaled tanh. The notebook initializes `a=1` and `b=0`. The detailed historical layer specification uses a sum rather than an average. The two forms have equivalent representational capacity after rescaling `a` by four, but different initialization and optimization behavior. The average-based implementation is preserved.

### Scaled tanh

All six hidden layers use `f(z) = 1.7159 tanh(2z/3)`, an odd, bounded nonlinearity. RBF outputs do not use tanh.

### RBF classification and MAP-style objective

For F6 representation `x` and class reference `w_i`, the output is `E_i = sum_k (x_k - w_ik)^2` over 84 components. Prediction selects the smallest distance. The historical references represent 7 × 12 character bitmaps with values ±1. This version loads ten distinct, fixed 12-row × 7-column digit bitmaps from the local `rbf_templates.py` module. The AI-assisted designs follow the historical bitmap representation but are not verified pixel-for-pixel replicas of Figure 3. No external template code is downloaded or executed.

The loss for label `y` is `E_y + log(exp(-j) + sum_i exp(-E_i))`, averaged across the batch, with `j=10`. The background term supplies an additional competing energy. `torch.logsumexp` computes the logarithmic term stably. Inference chooses one of ten digits without a rejection rule. The notebook's visualization computes softmax over negative distances only; these relative scores exclude the background term and should not be interpreted as calibrated confidence.

## Implementation choices and deviations

| Aspect | Historical design | This project |
|---|---|---|
| Subsampling | Detailed specification uses sum | Trainable average |
| Input intensity | Approximately −0.1 to 1.175 | 0 to 1 |
| Optimization | Diagonal curvature-informed updates and scheduled rates | Plain mini-batch SGD, fixed rate |
| Initialization | Paper-specific | PyTorch defaults; custom subsampling and RBF initialization |
| Templates | Designed character bitmaps | Historical-style bitmap designs; exact historical match not claimed |

The author’s notebook contains the network architecture, training, evaluation and visualization. The only separate Python module is `rbf_templates.py`, which defines the fixed reference templates. The notebook imports these using `from rbf_templates import digit_templates`. No random seed or exact dependency versions are specified.

## Dataset and training

MNIST is loaded via torchvision: 60,000 training images and 10,000 test images. Each 28 × 28 image is padded by two pixels on each side and converted to a floating-point tensor. No additional normalization or augmentation is applied.

| Setting | Value |
|---|---|
| Optimizer | SGD, no momentum or weight decay |
| Learning rate | 0.01, constant |
| Batch size | 64 |
| Epochs | 20 |
| Objective | MAP-style loss, j=10 |
| Training shuffle | Enabled |
| Test shuffle | Disabled |
| Device | CPU as written |

Epoch losses are unweighted means of batch means, as in the notebook. Accuracy is measured after training using the entire respective split.

## Results

Recorded results from the uploaded notebook using the local RBF template import:

| Metric | Value |
|---|---:|
| Training accuracy | 99.7967% (59,878 / 60,000) |
| Test accuracy | 98.93% (9,893 / 10,000) |
| Test error rate | 1.07% |
| Initial epoch average loss | 6.589522 |
| Final epoch average loss | 0.234814 |

![Recorded training loss](results/training_loss.png)

The [epoch loss CSV](results/training_loss.csv) and [accuracy metrics](results/metrics.json) are extracted from the saved notebook outputs. Epoch numbers in the CSV and chart are displayed as 1–20 rather than 0–19. All 20 epoch loss values and sample predictions are preserved in the notebook outputs. These are results of a single recorded run, not an independently reproduced benchmark. No model checkpoint is included. The bundled templates have the expected dimensions and distinct bipolar rows; the first template matches the notebook's printed reference. The saved output does not establish the exact values of the other nine templates used during training.

## Installation and usage

From the repository root, create an isolated Python environment (Python 3.11 or another version supported by your PyTorch installation):

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` (Linux/macOS) or `.venv\Scripts\activate` (Windows command prompt), then:

```sh
python -m pip install -r requirements.txt
```

For specific CPU/GPU builds, follow [PyTorch installation instructions](https://pytorch.org/get-started/locally/). Exact original dependency versions are unknown.

### Run the notebook

```sh
cd notebooks
jupyter notebook
```

Open `LeNET-5_implementation.ipynb` in Jupyter. Keep `rbf_templates.py` alongside the notebook so the local import works. Restart the kernel and run all cells in order. MNIST downloads on first use unless cached. Save the notebook after training and evaluation. Results may vary because no random seed is fixed.

## Repository layout

- `notebooks/`: LeNet-5 implementation notebook and `rbf_templates.py` (local reference templates)
- `results/`: recorded training loss CSV, loss plot and accuracy metrics
- `README.md`: project documentation
- `requirements.txt`: Python dependencies
- `.gitignore`: files excluded from version control
- `LICENSE`: add the MIT license through GitHub if desired

## References and acknowledgements

1. LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998). *Gradient-Based Learning Applied to Document Recognition*. Proceedings of the IEEE, 86(11), 2278–2324. https://doi.org/10.1109/5.726791 (Section II, Table I, Figure 3, Equations 7 and 9).
2. [MNIST](https://yann.lecun.com/exdb/mnist/) and [PyTorch/torchvision](https://pytorch.org/).

The model implementation, training pipeline and evaluation were written by the author. AI assistance was used for the replacement RBF bitmap designs, technical review and repository documentation.

## License

This project is released under the MIT License.
See the [LICENSE](LICENSE) file for details.

The license applies to the implementation and accompanying
materials in this repository. The original LeNet-5 research
paper and third-party libraries remain subject to their
respective copyrights and licenses.

## Experimental Studies

### Experiment 01 — Dropout Probability and Placement

- Dataset: Fashion-MNIST
- Total training runs: 25
- Controlled seeds: 42, 43, 44
- Analysis of accuracy, regularisation and generalisation

[View the complete experimental study](https://github.com/agastya-arch/lenet-5-pytorch/tree/experiment/dropout)

### Experiment 02 — Architectural Ablation Study

- Architectural configurations evaluated: 7
- Dataset: Fashion-MNIST
- Controlled seed: 42
- Comparison of dense and sparse C3 connectivity
- Comparison of original, average and max pooling
- Comparison of RBF and Softmax classifiers
- Analysis of accuracy, parameter count,
training time and generalisation

[View the complete experimental study](https://github.com/agastya-arch/lenet-5-pytorch/tree/experiment-02-architectural-ablation)

