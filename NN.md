# Neural Network from Scratch: Concept Revision Guide

> Focus: **concepts, the "why", and how things differ**. Code is kept to a minimum.

---

## Table of Contents

1. [The Big Picture](#1-the-big-picture)
2. [Network Architecture](#2-network-architecture)
3. [The Training Loop](#3-the-training-loop)
4. [Data Preparation](#4-data-preparation)
5. [Activation Functions](#5-activation-functions)
6. [Weight Initialization](#6-weight-initialization)
7. [Forward Propagation](#7-forward-propagation)
8. [Loss Function: Binary Cross-Entropy](#8-loss-function-binary-cross-entropy)
9. [Backpropagation and the Chain Rule](#9-backpropagation-and-the-chain-rule)
10. [Optimizers: SGD, Momentum, Adam](#10-optimizers-sgd-momentum-adam)
11. [Gradient Checking](#11-gradient-checking-debugging-backprop)
12. [Experiments and What They Teach](#12-experiments-and-what-they-teach)
13. [Scratch vs Keras vs scikit-learn](#13-scratch-vs-keras-vs-scikit-learn)
14. [➕ Overfitting and Regularization](#14--overfitting-and-regularization)
15. [➕ Other Important Missing Concepts](#15--other-important-missing-concepts)
16. [Interview Q&A](#16-interview-qa)
17. [One-Page Cheat Sheet](#17-one-page-cheat-sheet)

---

## 1. The Big Picture

**A neural network from scratch** is a fully connected network built with plain NumPy arrays, where every piece is a few readable lines:

| Piece | Role |
|---|---|
| Weight initialization | Where learning starts |
| Forward pass | Produce a prediction |
| Loss | Measure how wrong the prediction is |
| Backpropagation | Find how each weight contributed to the error |
| Optimizer | Update the weights to reduce the error |

**Why build it from scratch?**
- Frameworks like Keras hide everything behind `fit()`. Writing it yourself shows what `fit()` actually does.
- It makes failures *explainable*: vanishing gradients, exploding loss, dead neurons. You can print every array and see why.
- It is a favourite interview topic ("derive backprop", "why does a deep sigmoid network stop learning?").

**Core idea in one line:** *predict → measure error → compute blame for each weight → nudge weights → repeat.*

---

## 2. Network Architecture

The tutorial uses a **2-16-16-1** network:

```
Input (2) → Hidden 1 (16, ReLU) → Hidden 2 (16, ReLU) → Output (1, Sigmoid)
```

- **2 inputs**: the x/y coordinates of a point.
- **Two hidden layers of 16 neurons**: learn the non-linear boundary.
- **1 sigmoid output**: gives a probability `p` between 0 and 1 (class 1 if `p > 0.5`).

**What one neuron does (two steps):**
1. **Linear step**: weighted sum of inputs plus bias, `z = w·x + b`
2. **Non-linear step**: apply an activation, `a = f(z)`

**Parameter count (good to be able to compute):**
`(2×16 + 16) + (16×16 + 16) + (16×1 + 1) = 48 + 272 + 17 = 337` parameters.
Rule: a layer with `n_in` inputs and `n_out` neurons has `n_in × n_out` weights + `n_out` biases.

**Weights vs bias:**
- **Weights** decide *how much* each input matters.
- **Bias** shifts the neuron's activation threshold, so the decision boundary doesn't have to pass through the origin.

---

## 3. The Training Loop

Each training step has seven ingredients, split into a **forward pass** and a **backward pass**:

| Forward pass | Backward pass |
|---|---|
| Inputs | Loss |
| Weights | Optimizer |
| Bias | Weight update |
| Activation | |

**Terminology (frequently confused):**

| Term | Meaning | In this tutorial |
|---|---|---|
| **Epoch** | One full pass through the training data | 100 epochs |
| **Batch size** | Rows used for one gradient computation | 32 |
| **Iteration** | One weight update (one batch) | 24 per epoch |

`750 training rows ÷ 32 = 23.4`, so there are **24 iterations per epoch** (the last batch has 14 rows). Total updates: `24 × 100 = 2400`.

**Why shuffle every epoch?** So batches differ each time. This avoids the network learning the data's order and adds helpful noise to the gradient.

---

## 4. Data Preparation

**Dataset: `make_moons`**: two interleaving half-circles, one per class.

- **Not linearly separable**: no straight line splits them. Logistic regression (a single neuron) fails, so **hidden layers are needed**.
- `noise=0.2` makes the moons overlap slightly, so ~100% accuracy is impossible (this is why the test accuracy tops out around 96–97%).

**Key preprocessing points:**

1. **Train/test split (750 / 250)**: test data must stay unseen.
2. **Feature scaling (StandardScaler)**: fit the scaler on **training data only**, then apply it to the test data.
   - *Why?* Fitting on all data leaks test-set information into training (**data leakage**).
   - *Why scale at all?* Features on different scales create an elongated loss surface; gradient descent zig-zags and trains slowly. Scaling also keeps `z` in a sensible range for activations.
3. **Labels reshaped to a column**: so the shape matches the network's output (one column of probabilities). A shape mismatch can silently broadcast and give wrong losses.

---

## 5. Activation Functions

### Why do we need them at all? (➕ interview favourite)
Without non-linear activations, stacking layers is pointless: a composition of linear functions is **still just one linear function**. Activations are what let a network model curves like the moons.

### ReLU vs Sigmoid

| | **ReLU** | **Sigmoid** |
|---|---|---|
| Formula | `max(0, z)` | `1 / (1 + e^-z)` |
| Output range | `[0, ∞)` | `(0, 1)` |
| Derivative | `1` if `z > 0`, else `0` | `σ(z)(1 − σ(z))`, **max 0.25** |
| Gradient flow | Passes through unchanged when active | Shrinks at every layer |
| Cost | Very cheap | Needs `exp` |
| Typical use | **Hidden layers** | **Output layer** for binary classification |
| Main risk | **Dying ReLU** | **Vanishing gradient**, saturation |

**Why the derivative matters:** backprop multiplies by `f′(z)` at every layer. If `f′ ≤ 0.25` (sigmoid), the gradient shrinks geometrically with depth. If `f′ = 1` (active ReLU), it doesn't.

**Dying ReLU:** if a neuron's `z` is negative for *every* input, its output is 0, its derivative is 0, and it receives no gradient, so it never recovers. Typically caused by too-large learning rates or bad initialization.

### ➕ Other activations worth knowing

| Activation | Key point |
|---|---|
| **Tanh** | Range `(-1, 1)`, zero-centred (better than sigmoid for hidden layers), but still saturates |
| **Leaky ReLU / PReLU** | Small slope for `z < 0` to avoid dying ReLU |
| **Softmax** | Multi-class output layer; converts scores into probabilities that sum to 1 |
| **GELU / Swish** | Smooth ReLU-like functions used in transformers and modern networks |

**Which activation where? (rule of thumb)**

| Layer | Task | Activation |
|---|---|---|
| Hidden | Most cases | ReLU (or Leaky ReLU / GELU) |
| Output | Binary classification | Sigmoid |
| Output | Multi-class (one label) | Softmax |
| Output | Multi-label | Sigmoid per class |
| Output | Regression | None (linear) |

---

## 6. Weight Initialization

Weights must start **small, different from each other, and with variance suited to the activation**.

| Method | Std deviation | Pairs with |
|---|---|---|
| **He normal** | `√(2 / n_in)` | **ReLU** |
| **Xavier / Glorot normal** | `√(2 / (n_in + n_out))` | **Sigmoid / Tanh** |

Biases start at **0**, since random weights already make neurons different.

### Why not other choices?

| Bad choice | Problem |
|---|---|
| **All zeros (or all equal)** | **Symmetry problem**: every neuron in a layer computes the same thing and gets the same gradient, so they stay identical forever. The layer behaves like one neuron. |
| **Too small** | Signal and gradients shrink layer by layer, causing **vanishing gradients**. |
| **Too large** | Signal and gradients blow up, causing **exploding gradients**; sigmoid/tanh saturate. |

**Why different formulas?** ReLU zeros out about half its inputs, so it needs roughly *double* the variance (the factor 2 in He) to keep the signal's magnitude steady from layer to layer. Xavier assumes a symmetric activation like tanh.

> Both formulas give a **standard deviation**, which is what `np.random.normal` expects, not a variance.

---

## 7. Forward Propagation

For each layer, for all rows at once (vectorized):

```
z = a_prev · W + b        (matrix product, then add bias)
a = activation(z)
```

- Hidden layers use ReLU (or sigmoid); the **last layer always uses sigmoid** here, so output `p` is a probability.
- **Cache**: store each layer's input `a_prev` and `z`. Backprop needs both. (This is why training uses more memory than inference.)
- **Vectorization**: using matrix multiplication over a whole batch instead of Python loops over rows is what makes NumPy training practical.

**Shapes sanity check** (a classic bug source):
`(batch, n_in) @ (n_in, n_out) → (batch, n_out)`

---

## 8. Loss Function: Binary Cross-Entropy

```
L = −mean( y·log(p) + (1−y)·log(1−p) )
```

**Intuition:** it heavily penalizes being *confidently wrong*. If the true label is 1 and `p → 0`, then `−log(p) → ∞`.

**Practical details**
- **Clipping** `p` to `[1e-12, 1−1e-12]` prevents `log(0) = −∞`.
- **Sanity benchmark:** a network outputting `0.5` for everything scores `ln 2 = 0.693`, the coin-toss loss.
  - Loss **stuck at 0.693** → the network has learned nothing.
  - Loss **well above 0.693** → worse than random; learning rate is usually too high.

### Loss vs cost (terminology)
- **Loss**: error on a *single* example.
- **Cost**: average loss over a batch or dataset. (Often used interchangeably.)

### ➕ Why BCE instead of MSE for classification?
- With a sigmoid output, **MSE gives a non-convex loss with tiny gradients** when the prediction is confidently wrong (saturation), so learning is slow.
- **BCE + sigmoid** gives the clean gradient `p − y`: large when wrong, small when right.
- BCE is also the **maximum-likelihood** loss for a Bernoulli (yes/no) output.

### Choosing a loss

| Task | Loss | Output activation |
|---|---|---|
| Regression | MSE (smooth, punishes outliers), MAE (robust), Huber (best of both) | Linear |
| Binary classification | Binary cross-entropy | Sigmoid |
| Multi-class | Categorical cross-entropy | Softmax |

---

## 9. Backpropagation and the Chain Rule

**What it is:** an efficient way to compute `∂Loss/∂weight` for *every* weight by applying the **chain rule** backwards from the output to the input.

**Why backward?** Re-using intermediate results from the layer ahead makes it cost about the same as one forward pass. Computing each weight's gradient separately would be vastly more expensive.

### The elegant shortcut
With **sigmoid output + binary cross-entropy**, the derivatives cancel into:

```
dL/dz (output layer) = p − y
```

Prediction minus truth. Simple and numerically stable. (The same neat result holds for softmax + categorical cross-entropy.)

### Per-layer rules

```
dW[l]   = a[l-1]ᵀ · dz[l]                 weight gradient
db[l]   = sum of dz[l] over rows           bias gradient
dz[l-1] = (dz[l] · W[l]ᵀ) ⊙ f′(z[l-1])    one hop backward
```

Read the last line as: *"carry the error back through the weights it came through, then scale by the activation's slope."*

- Divide by the number of rows once, at the start (`dz = (p − y) / n`), so gradients correspond to the **mean** loss.

### Weight update
```
w_new = w_old − η × (gradient direction)
```
`η` is the **learning rate**. A tiny gradient means `w_new ≈ w_old`, so learning stalls. This is the heart of the vanishing gradient problem.

### Vanishing gradients: the link to the chain rule
Every hop multiplies by another `f′(z)`. With sigmoid (`f′ ≤ 0.25`) over many layers, the product shrinks exponentially. Early layers barely get any signal.

---

## 10. Optimizers: SGD, Momentum, Adam

All follow `w = w − η × direction`. They differ in **how the direction is computed**.

| Optimizer | Direction | Idea | Pros | Cons |
|---|---|---|---|---|
| **SGD** | Raw mini-batch gradient | Step downhill | Simple, generalizes well | Noisy, slow, sensitive to learning rate |
| **Momentum** | Exponentially weighted average of past gradients, `V = βV + (1−β)g` | Roll like a ball; noise cancels, consistent directions build speed | Smoother, faster than SGD | One more hyperparameter (β ≈ 0.9) |
| **Adam** | Momentum **plus** per-weight scaling by the average of squared gradients, with bias correction | Each weight gets its own adaptive step size | Fast, robust defaults | Can generalize slightly worse than tuned SGD; more memory |

### Adam in plain words
1. Keep a running average of gradients, `V` (the **momentum** part).
2. Keep a running average of *squared* gradients, `S` (the **RMSprop** part).
3. **Bias-correct** both (they start at zero, so early estimates are too small).
4. Step = `η × V̂ / (√Ŝ + ε)`.

Dividing by `√S` means **weights with consistently small gradients get relatively larger steps**, and weights with large gradients get smaller ones.

Defaults: `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8`.

### Gradient descent flavours (➕ clarity)

| Type | Data per update | Trade-off |
|---|---|---|
| **Batch GD** | Entire dataset | Stable, but slow and memory-heavy |
| **Stochastic GD** | 1 row | Very noisy |
| **Mini-batch GD** | e.g. 32 rows | **The practical default**: GPU-friendly, moderate noise |

### What the tutorial's run showed
- **Adam** reached 95% test accuracy at **epoch 7**, momentum at **16**, SGD at **23**.
- **Momentum's loss curve was ~4× smoother** than SGD's.
- All three ended with similar final loss (0.074–0.084). On small problems the optimizer changes **how fast** you converge, not **where** you end up.

### The optimizer family tree (how they differ)
```
SGD → + Momentum (smooth direction)
SGD → Adagrad (per-weight rates, but accumulates forever → rate shrinks to ~0)
    → RMSprop / Adadelta (fix Adagrad with a decaying average)
Momentum + RMSprop + bias correction = Adam
```

---

## 11. Gradient Checking (Debugging Backprop)

**Problem:** a bug in backprop doesn't crash. The network just trains badly and nothing says why.

**Fix:** compare against a **numerical gradient**. Nudge one weight by a tiny `h`, measure how the loss changes:

```
numerical gradient ≈ (L(w + h) − L(w − h)) / 2h
```

If it matches the backprop gradient (to ~8 decimals in the tutorial), your chain rule is correct.

- Use the **centred difference** (`±h`), which is more accurate than one-sided.
- It is **slow**, so use it only for debugging, never during real training.
- Tutorial test: replacing `f′(z)` with `1` makes the two numbers disagree, proving the check catches bugs.

---

## 12. Experiments and What They Teach

The tutorial's real strength is that each failure mode is *demonstrated*.

### Experiment 1: ReLU vs Sigmoid hidden layers (same network, same Adam, 100 epochs)

| | Final loss | Test accuracy |
|---|---|---|
| **ReLU** (He init) | 0.074 | ~0.964 |
| **Sigmoid** (Xavier init) | 0.272 | ~0.828 |

**Why:** sigmoid's derivative (≤ 0.25) shrinks gradients, so the network learned a nearly straight line (~83% on the moons) and bent it very slowly. ReLU passes gradients through unchanged.

### Experiment 2: Vanishing gradients (8 hidden layers)

- **Sigmoid:** gradient norms shrink from ~0.35 (output layer) to ~6e-6 (first layer): about **55,000× smaller**.
- **ReLU:** gradients stay roughly 0.1–0.4 in every layer.
- After 100 epochs, the deep sigmoid net's loss is still **0.694 (ln 2)**, with test accuracy at **0.532** (the majority-class rate). It learned nothing.

**Takeaway:** depth + sigmoid + chain rule = vanishing gradients. Fix with ReLU-family activations, proper initialization, batch norm, or residual connections.

### Experiment 3: Exploding / diverging loss (learning rate too large)

| | lr = 0.1 | lr = 10 |
|---|---|---|
| Loss behaviour | Falls steadily | Jumps to ~1.95 in epoch 1 (worse than random) |
| Largest weight | ~2.5 | ~2,570 |
| Dead ReLUs (layer 2) | none | **all 16** |
| Test accuracy | ~0.948 | ~0.532 (one class only) |

**Why:** each step overshoots the minimum and lands higher on the other side; weights explode, neurons die, and `exp` overflows in the sigmoid (`RuntimeWarning: overflow`).

### Diagnostic cheat sheet

| Symptom | Likely cause |
|---|---|
| Loss stuck at **0.693** (binary) | Network outputs ~0.5; vanishing gradients, dead neurons, learning rate far too small, or bug |
| Loss **above 0.693** or rising | Learning rate too high |
| `NaN` / overflow warnings | Exploding values, learning rate too high, or `log(0)` |
| Train loss falls, test accuracy poor | Overfitting (see section 14) |
| Gradients differ by orders of magnitude between layers | Vanishing/exploding gradients |

---

## 13. Scratch vs Keras vs scikit-learn

| Step | NumPy scratch | Keras | scikit-learn `MLPClassifier` |
|---|---|---|---|
| Layers | List of `[W, b]` | `Dense(16, activation='relu')` | `hidden_layer_sizes=(16, 16)` |
| Initialization | Written by hand (He/Xavier) | `kernel_initializer` (Glorot uniform default) | Fixed internally |
| Gradients | Manual chain rule | **Automatic differentiation** | Built-in backprop |
| Optimizer | Hand-coded | `optimizer='adam'` | `solver='adam'` / `'sgd'` |
| Hardware | CPU | CPU / GPU | CPU |
| Best for | Understanding every number | Real models, CNNs, large data | Quick tabular baseline |

**Validation:** scikit-learn's MLP gave nearly identical results (ReLU ≈ 0.972 vs 0.964; sigmoid 0.828 in both), showing the **sigmoid plateau is a property of the network**, not a bug in the NumPy code.

**Autograd vs manual backprop:** frameworks build a computation graph and differentiate it automatically, so you never write `backward()` yourself, but they implement the same chain rule.

---

## 14. ➕ Overfitting and Regularization

*(Not in the tutorial, but almost always asked.)*

**Overfitting:** the model memorizes training data (low train loss) but performs poorly on unseen data (high test/validation loss).

**Detecting it:** training loss keeps falling while **validation loss starts rising**.

| Technique | How it works |
|---|---|
| **L2 regularization (weight decay)** | Adds `λ‖w‖²` to the loss, penalizing large weights, so smoother boundaries |
| **L1 regularization** | Adds `λ‖w‖₁`, pushing some weights to exactly 0 (sparsity) |
| **Dropout** | Randomly turns off neurons during training so the network can't rely on specific ones; acts like averaging many sub-networks. **Off at inference.** |
| **Early stopping** | Stop when validation loss stops improving |
| **More data / augmentation** | The most reliable fix |
| **Smaller network** | Less capacity to memorize |

**Underfitting vs overfitting:**
- Underfit: high train *and* test error (model too simple or trained too little).
- Overfit: low train error, high test error (model too complex for the data).

> In the tutorial, the moons at `noise=0.2` plateau at ~96–97% because of genuine class overlap (irreducible error), not overfitting.

---

## 15. ➕ Other Important Missing Concepts

### 15.1 Train / Validation / Test split
- **Train**: fit the weights.
- **Validation**: tune hyperparameters (learning rate, layers, epochs).
- **Test**: final, one-time unbiased estimate. Never tune on it.

The tutorial uses only train/test; real projects need a validation set.

### 15.2 Batch Normalization
Normalizes each layer's inputs over the mini-batch. Allows **higher learning rates**, makes training more stable, reduces sensitivity to initialization, and helps with vanishing gradients in deep nets.

### 15.3 Exploding gradients and gradient clipping
Opposite of vanishing: gradients grow exponentially (common in RNNs). **Gradient clipping** (cap the gradient norm) is the standard fix.

### 15.4 Learning rate: the most important hyperparameter
- Too small → painfully slow, can stall.
- Too large → overshoots, diverges.
- **Learning-rate schedules** (step decay, cosine, warm-up) start big and shrink over time.
- Typical starting points: Adam `1e-3` (Keras default; the tutorial uses `1e-2` to converge within 100 epochs), SGD `1e-1` to `1e-2`.

### 15.5 Universal Approximation Theorem
A network with **one hidden layer and enough neurons** can approximate any continuous function. In practice, *deeper* networks learn complex functions with far fewer parameters and generalize better.

### 15.6 Softmax + categorical cross-entropy (multi-class extension)
Swap the output to softmax with one neuron per class and use categorical cross-entropy. The gradient at the output is still `p − y`.

### 15.7 Residual connections (ResNets)
Skip connections let gradients flow directly past layers, which is a major modern fix for vanishing gradients in very deep networks.

### 15.8 Hyperparameters vs parameters

| Parameters | Hyperparameters |
|---|---|
| Learned during training (weights, biases) | Set by you (learning rate, layers, neurons, batch size, epochs, β, dropout rate) |

### 15.9 Convergence criteria and reproducibility
Set random seeds (initialization and shuffling) so experiments are reproducible. Different seeds give slightly different results.

---

## 16. Interview Q&A

**Q1. Why can't we initialize all weights to zero?**
Symmetry: all neurons in a layer compute identical outputs and receive identical gradients, so they never differentiate. Random initialization breaks the symmetry.

**Q2. Why do we need activation functions?**
Without non-linearity, any number of layers collapses into a single linear transformation, so the network could never learn curved decision boundaries.

**Q3. What is the vanishing gradient problem and how do you fix it?**
Gradients shrink as they are multiplied through many layers (sigmoid's derivative ≤ 0.25), so early layers barely learn. Fixes: ReLU-family activations, He/Xavier initialization, batch normalization, residual connections, and gated architectures (LSTM/GRU) for sequences.

**Q4. What is the exploding gradient problem?**
Gradients grow exponentially through layers, causing huge weight updates and `NaN`s. Fixes: gradient clipping, lower learning rate, good initialization, batch normalization.

**Q5. ReLU vs sigmoid: when and why?**
ReLU in hidden layers: cheap and doesn't saturate for positive `z`, so gradients flow. Sigmoid at the output for binary probabilities. Sigmoid in deep hidden stacks causes vanishing gradients.

**Q6. What is the dying ReLU problem?**
A neuron whose `z` is always negative outputs 0 with derivative 0, so it never updates again. Mitigate with Leaky ReLU, lower learning rates, and He initialization.

**Q7. Explain backpropagation in one minute.**
Run a forward pass and cache intermediates. Compute the loss. Starting at the output, apply the chain rule layer by layer: multiply by the weights the error came through and by the activation derivative, to get the gradient for every weight. Then the optimizer updates each weight against its gradient.

**Q8. Why is the output-layer gradient `p − y`?**
Sigmoid's derivative `p(1−p)` cancels the `1/(p(1−p))` term from the cross-entropy derivative, leaving `p − y`.

**Q9. Why BCE rather than MSE for classification?**
BCE with sigmoid gives strong gradients when the model is confidently wrong. MSE with sigmoid gives weak gradients in that case (saturation) and a non-convex surface. BCE is also the maximum-likelihood loss for Bernoulli outputs.

**Q10. How is Adam different from SGD with momentum?**
Momentum smooths the *direction*. Adam also adapts the *step size per weight* using the average of squared gradients, plus bias correction. Adam converges faster with less tuning, though well-tuned SGD+momentum can generalize slightly better.

**Q11. What is bias correction in Adam?**
`V` and `S` start at 0, so early averages are biased toward 0. Dividing by `(1 − β^t)` corrects the underestimate in the first steps.

**Q12. Batch vs mini-batch vs stochastic gradient descent?**
Batch uses all data (stable, slow), stochastic uses one row (noisy), mini-batch uses a small group (the best balance of speed, stability, and hardware efficiency).

**Q13. How do He and Xavier initialization differ?**
He (`√(2/n_in)`) accounts for ReLU zeroing half the activations; Xavier (`√(2/(n_in+n_out))`) suits symmetric activations like tanh/sigmoid. Both aim to keep the signal's variance steady across layers.

**Q14. Your loss is stuck at 0.693 on a binary problem. What do you check?**
It means the network outputs ~0.5 for everything. Check: learning rate, vanishing gradients (print per-layer gradient norms), dead ReLUs, initialization, label/shape bugs, unscaled inputs.

**Q15. Why scale features, and why fit the scaler on training data only?**
Scaling gives a well-conditioned loss surface and stable activations. Fitting only on training data prevents test-set information from leaking into training.

**Q16. How do you verify your backprop is correct?**
Gradient checking against the centred numerical derivative `(L(w+h) − L(w−h)) / 2h`.

**Q17. Why do we cache values in the forward pass?**
Backprop needs each layer's input and pre-activation `z` to compute weight gradients and activation derivatives. This is also why training takes more memory than inference.

**Q18. How would you extend this network to multi-class classification?**
Use one output neuron per class, softmax activation, categorical cross-entropy loss, and one-hot labels. The output-layer gradient is still `p − y`.

**Q19. What is the difference between a parameter and a hyperparameter?**
Parameters (weights, biases) are learned; hyperparameters (learning rate, depth, width, batch size) are chosen by you and tuned on a validation set.

**Q20. How does dropout work and what happens at test time?**
During training it randomly zeroes neurons (with probability `p`) so the network can't over-rely on any single one. At inference all neurons are active (the scaling is handled so expected activations match).

---

## 17. One-Page Cheat Sheet

```
ARCHITECTURE   2 → 16 (ReLU) → 16 (ReLU) → 1 (Sigmoid)       337 params

TRAINING LOOP  shuffle → mini-batch → forward → loss → backward → optimizer step
               750 rows / 32 = 24 iterations per epoch × 100 epochs

FORWARD        z = a·W + b ;  a = f(z)          (cache a and z)
LOSS (BCE)     −mean[ y·log p + (1−y)·log(1−p) ]    baseline ln 2 = 0.693
BACKWARD       dz_out = p − y
               dW = a_prevᵀ·dz ;  db = Σdz ;  dz_prev = (dz·Wᵀ) ⊙ f′(z_prev)
UPDATE         w ← w − η · direction

INIT           ReLU → He: √(2/n_in)      Sigmoid/tanh → Xavier: √(2/(n_in+n_out))
               never zeros (symmetry); biases = 0

ACTIVATIONS    ReLU hidden | Sigmoid binary out | Softmax multi-class out | Linear regression out
               σ′ ≤ 0.25 → vanishing gradients ; ReLU′ ∈ {0,1} → dying ReLU

OPTIMIZERS     SGD (noisy) → Momentum (smooth) → Adam (smooth + adaptive step, bias-corrected)
               Adam defaults: β1 0.9, β2 0.999, ε 1e-8

FAILURE MODES  loss = 0.693 forever → vanishing grads / dead neurons / lr too small
               loss > 0.693, NaN, overflow → lr too high / exploding
               train ↓ but val ↑ → overfitting → regularize

DEBUGGING      gradient check · print per-layer gradient norms · count dead ReLUs
               overfit a tiny batch first · check shapes · check for data leakage
```
