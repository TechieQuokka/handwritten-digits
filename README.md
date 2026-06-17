# MNIST Handwritten Digit Classifier in C

A from-scratch implementation of a fully-connected neural network trained on the MNIST dataset, written in pure C with no external ML libraries.

---

## Project Structure

```
handwritten-digits/
├── main.c        — Entry point
├── network.h     — Structs & function declarations
├── network.c     — Network initialization, Xavier weight init, memory management
├── forward.c     — Forward pass (sigmoid + softmax)
├── backward.c    — Backward pass (cross-entropy gradient + weight update)
├── data.c        — CSV data loader
├── train.c       — Training loop & accuracy evaluation
├── Makefile
├── mnist_data/
│   ├── train.csv — 60,000 training samples
│   └── test.csv  — 10,000 test samples
└── download_mnist.py — MNIST downloader & CSV exporter
```

---

## Network Architecture

```
Input (784) → Hidden1 (128) → Hidden2 (64) → Output (10)
```

| Layer   | Size | Activation |
|---------|------|------------|
| Input   | 784  | —          |
| Hidden1 | 128  | Sigmoid    |
| Hidden2 | 64   | Sigmoid    |
| Output  | 10   | Softmax    |

---

## Mathematical Background

### 1. Forward Pass

Each layer computes a weighted sum followed by an activation function.

**Pre-activation (linear transformation):**

```
z^(l) = W^(l) * a^(l-1) + b^(l)
```

**Sigmoid activation (hidden layers):**

```
sigmoid(z) = 1 / (1 + e^(-z))
```

**Softmax activation (output layer):**

```
softmax(z_i) = e^(z_i) / Σ e^(z_j)    for j = 0..9
```

Softmax converts raw scores into a probability distribution over 10 classes.

---

### 2. Loss Function — Cross-Entropy

```
L = -log(p_y)
```

Where `p_y` is the predicted probability for the correct class `y`. Cross-entropy penalizes confident wrong predictions heavily.

---

### 3. Backward Pass (Backpropagation)

**Output layer gradient** (softmax + cross-entropy combined):

```
δ^(out)_i = p_i - 1(i == y)
```

This simplification arises because the derivative of cross-entropy loss with respect to softmax input reduces cleanly to `(predicted - one_hot_target)`.

**Hidden layer gradient:**

```
δ^(l) = (W^(l+1)^T * δ^(l+1)) ⊙ sigmoid'(a^(l))
```

Where sigmoid derivative is:

```
sigmoid'(a) = a * (1 - a)
```

**Weight & bias update (Gradient Descent):**

```
W^(l) := W^(l) - lr * δ^(l) * (a^(l-1))^T
b^(l) := b^(l) - lr * δ^(l)
```

---

### 4. Weight Initialization — Xavier

Random initialization scaled by the number of input connections:

```
w ~ Uniform(-√(2/n_in), +√(2/n_in))
```

Xavier initialization prevents vanishing/exploding gradients at the start of training.

---

## Hyperparameters

| Parameter     | Value |
|---------------|-------|
| Learning Rate | 0.01  |
| Epochs        | 20    |
| Batch Size    | 1 (SGD) |
| Hidden Units  | 128, 64 |
| Optimizer     | SGD   |

---

## Getting Started

### 1. Download MNIST dataset

```bash
python download_mnist.py
```

This downloads MNIST from `ossci-datasets.s3.amazonaws.com` and saves:
- `mnist_data/train.csv` — 60,000 samples
- `mnist_data/test.csv`  — 10,000 samples

CSV format: `label, pixel_0, pixel_1, ..., pixel_783` (pixels normalized to 0.0–1.0)

### 2. Build

```bash
make
```

### 3. Train & Evaluate

```bash
./mnist_nn
```

Custom CSV paths:

```bash
./mnist_nn path/to/train.csv path/to/test.csv
```

---

## Results

Actual benchmark results (CPU only, SGD, lr=0.01):

| Epoch | Loss      | Train Accuracy | Test Accuracy |
|-------|-----------|----------------|---------------|
| 1     | 36988.06  | 91.12%         | 91.11%        |
| 2     | 13743.06  | 94.21%         | 94.10%        |
| 3     | 9674.63   | 95.81%         | 95.36%        |
| 4     | 7474.46   | 96.74%         | 96.23%        |
| 5     | 6074.57   | 97.30%         | 96.80%        |
| 6     | 5079.44   | 97.68%         | 97.02%        |
| 7     | 4319.48   | 97.95%         | 97.11%        |
| 8     | 3710.36   | 98.11%         | 97.12%        |
| 9     | 3205.04   | 98.31%         | 97.19%        |
| 10    | 2776.16   | 98.44%         | 97.22%        |
| 11    | 2405.92   | 98.57%         | 97.27%        |
| 12    | 2080.92   | 98.71%         | 97.39%        |
| 13    | 1792.92   | 98.84%         | 97.41%        |
| 14    | 1536.37   | 98.98%         | 97.42%        |
| 15    | 1309.87   | 99.07%         | 97.51%        |
| 16    | 1115.66   | 99.19%         | 97.56%        |
| 17    | 952.37    | 99.31%         | 97.59%        |
| 18    | 815.75    | 99.39%         | 97.62%        |
| 19    | 701.09    | 99.48%         | 97.68%        |
| 20    | 603.57    | 99.55%         | 97.67%        |

- Final Train Accuracy: **99.55%**
- Final Test Accuracy:  **97.67%**

---

## References

### Papers

- **LeCun et al. (1998)** — *Gradient-Based Learning Applied to Document Recognition*
  Introduces the MNIST dataset and convolutional neural networks for digit recognition.
  https://ieeexplore.ieee.org/document/726791

- **Rumelhart, Hinton & Williams (1986)** — *Learning Representations by Back-propagating Errors*
  The foundational paper on the backpropagation algorithm.
  https://www.nature.com/articles/323533a0

- **Glorot & Bengio (2010)** — *Understanding the Difficulty of Training Deep Feedforward Neural Networks*
  Introduces Xavier initialization used in this project.
  http://proceedings.mlr.press/v9/glorot10a.html

- **Bishop (1995)** — *Neural Networks for Pattern Recognition*
  Comprehensive theoretical background on MLPs, cross-entropy loss, and softmax.
  Oxford University Press.

### Dataset

- **MNIST Database** — Yann LeCun, Corinna Cortes, Christopher Burges
  http://yann.lecun.com/exdb/mnist/
