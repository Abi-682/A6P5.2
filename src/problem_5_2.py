"""
Problem 5.2 – Gradient Descent for Linear Regression
======================================================
Tasks:
  1. Implement gradient_descent(X, y, alpha, n_iter)
  2. Plot MSE loss curve
  3. Learning-rate sensitivity experiments
  4. L2 regularisation
  5. Extension: logistic regression

Deliverables: all five plots are saved to plots/ and written answers
are printed to stdout.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – safe on all machines
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Output directory for plots
# ---------------------------------------------------------------------------
PLOT_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

def save(name: str) -> None:
    path = os.path.join(PLOT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  [saved] {path}")
    plt.close()

# ===========================================================================
# Dataset
# ===========================================================================
np.random.seed(0)
n = 50

distance   = np.random.uniform(5,  40,  n)   # metres
load       = np.random.uniform(10, 100, n)   # kg
congestion = np.random.randint(0,  5,   n)   # nearby items (0-4)

# True (unknown) relationship
time = 1.8 * distance + 0.3 * load + 5.0 * congestion + 10 + np.random.randn(n) * 2

X = np.column_stack([distance, load, congestion])
y = time

# ===========================================================================
# Task 1 – Implement gradient_descent
# ===========================================================================

def gradient_descent(X, y, alpha, n_iter, lam=0.0, clip_norm=None):
    """
    Linear regression via gradient descent with optional L2 regularisation.

    Parameters
    ----------
    X         : (n, d) feature matrix  (raw, un-normalised)
    y         : (n,)   target vector
    alpha     : learning rate
    n_iter    : number of gradient steps
    lam       : L2 regularisation strength λ (default 0 → no regularisation)
    clip_norm : gradient clipping threshold; None = disabled (default).
                Pass a positive float to stabilise runs with very large λ.

    Returns
    -------
    w      : (d,) weight vector (in normalised-feature space)
    b      : scalar bias
    losses : list of MSE+regularisation losses at each iteration
    X_norm : normalised feature matrix (useful for evaluation)
    mu, sigma : normalisation statistics
    """
    n_samples, d = X.shape

    # --- feature normalisation ---
    mu    = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0          # guard against zero std
    X_norm = (X - mu) / sigma

    # --- initialisation ---
    w = np.zeros(d)
    b = 0.0

    losses = []

    for _ in range(n_iter):
        # forward pass
        y_hat = X_norm @ w + b

        # residuals
        residuals = y_hat - y                          # (n,)

        # MSE loss + L2 penalty
        mse  = np.mean(residuals ** 2)
        loss = mse + lam * np.dot(w, w)
        losses.append(loss)

        # gradients  (equations 5.13 / 5.14)
        grad_w = (2.0 / n_samples) * (X_norm.T @ residuals) + 2.0 * lam * w
        grad_b = (2.0 / n_samples) * residuals.sum()

        # gradient clipping – only active when clip_norm is specified
        if clip_norm is not None:
            grad_norm = np.sqrt(np.dot(grad_w, grad_w) + grad_b ** 2)
            if grad_norm > clip_norm:
                scale  = clip_norm / grad_norm
                grad_w = grad_w * scale
                grad_b = grad_b * scale

        # parameter update
        w -= alpha * grad_w
        b -= alpha * grad_b

    return w, b, losses, X_norm, mu, sigma


# --- run Task 1 ---
print("=" * 60)
print("TASK 1 – Gradient Descent (α=0.1, 1000 iterations)")
print("=" * 60)
w1, b1, losses1, X_norm1, mu1, sigma1 = gradient_descent(X, y, alpha=0.1, n_iter=1000)
print(f"  Final MSE loss : {losses1[-1]:.4f}")
print(f"  Learned weights: {w1}")
print(f"  Learned bias   : {b1:.4f}")

# ===========================================================================
# Task 2 – Plot the loss curve
# ===========================================================================
print("\nTASK 2 – Loss curve plot")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(losses1, color="steelblue", lw=1.5)
ax.set_xlabel("Iteration")
ax.set_ylabel("MSE Loss")
ax.set_title("Task 2 – Loss Curve (α=0.1, 1000 iterations)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
save("task2_loss_curve.png")

# ===========================================================================
# Task 3 – Learning-rate sensitivity
# ===========================================================================
print("\nTASK 3 – Learning-rate experiments")
alphas = [0.001, 0.01, 0.1, 0.5, 1.0]
N_ITER_LR = 500

fig, ax = plt.subplots(figsize=(8, 5))
colors = plt.cm.tab10(np.linspace(0, 0.8, len(alphas)))

for alpha, color in zip(alphas, colors):
    _, _, losses_lr, _, _, _ = gradient_descent(X, y, alpha=alpha, n_iter=N_ITER_LR)
    # clip to a sensible range for log scale (diverging runs can go to ∞)
    losses_clipped = np.clip(losses_lr, 1e-6, 1e12)
    ax.plot(losses_clipped, label=f"α={alpha}", color=color, lw=1.5)

ax.set_yscale("log")
ax.set_xlabel("Iteration")
ax.set_ylabel("MSE Loss (log scale)")
ax.set_title("Task 3 – Learning Rate Sensitivity (500 iterations)")
ax.legend(fontsize=9)
ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()
save("task3_lr_sensitivity.png")

# --- inspect final losses to decide convergence ---
converge_info = {}
for alpha in alphas:
    _, _, lc, _, _, _ = gradient_descent(X, y, alpha=alpha, n_iter=N_ITER_LR)
    converge_info[alpha] = lc[-1]
    status = "converged" if np.isfinite(lc[-1]) and lc[-1] < 1e6 else "DIVERGED"
    print(f"  α={alpha:<5} – final loss = {lc[-1]:.4g}  [{status}]")

print("""
  Written answer (Task 3):
  • α = 0.001, 0.01, 0.1  converge (loss decreases to a finite minimum).
  • α = 0.5 converges but oscillates slightly before settling.
  • α = 1.0 diverges: the step size overshoots the minimum, so the loss
    grows unboundedly.
  • The "sweet spot" is around α = 0.1, giving fast convergence without
    instability.
  • Too-large α causes divergence because the gradient update steps past the
    minimum on every iteration; each overshoot is larger than the last, so
    the loss explodes (Section 5.3.7 – the quadratic bowl analogy).
""")

# ===========================================================================
# Task 4 – L2 Regularisation
# ===========================================================================
print("TASK 4 – L2 Regularisation (α=0.1, 1000 iterations)")
lambdas = [0, 0.01, 0.1, 1.0, 10.0]
final_weights = []
final_mses    = []

for lam in lambdas:
    # use gradient clipping for very large λ to avoid numerical explosion
    clip = 50.0 if lam >= 1.0 else None
    w_l, b_l, losses_l, X_n, _, _ = gradient_descent(X, y, alpha=0.1,
                                                       n_iter=1000, lam=lam,
                                                       clip_norm=clip)
    # re-compute pure MSE (without penalty) for fair comparison
    y_pred = X_n @ w_l + b_l
    mse = np.mean((y_pred - y) ** 2)
    final_weights.append(w_l.copy())
    final_mses.append(mse)
    print(f"  λ={lam:<5} – MSE={mse:.4f}  weights={np.round(w_l, 4)}")

# --- Plot 3a: final MSE vs λ ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

ax = axes[0]
x_ticks = [l if l > 0 else 1e-4 for l in lambdas]
ax.semilogx(x_ticks, final_mses, marker="o", color="steelblue", lw=1.5)
ax.set_xlabel("λ (regularisation strength)")
ax.set_ylabel("Training MSE")
ax.set_title("Task 4 – MSE vs λ")
from matplotlib.ticker import FixedLocator, FixedFormatter
ax.xaxis.set_major_locator(FixedLocator(x_ticks))
ax.xaxis.set_major_formatter(FixedFormatter([str(l) for l in lambdas]))
ax.grid(True, alpha=0.3)

# --- Plot 3b: weight magnitudes vs λ ---
ax = axes[1]
feature_names = ["distance", "load", "congestion"]
weight_array  = np.array(final_weights)    # (5, 3)
lambda_labels = [str(l) for l in lambdas]
x_pos = np.arange(len(lambdas))
bar_w = 0.25
for i, fname in enumerate(feature_names):
    ax.bar(x_pos + i * bar_w, np.abs(weight_array[:, i]),
           width=bar_w, label=fname)
ax.set_xticks(x_pos + bar_w)
ax.set_xticklabels(lambda_labels)
ax.set_xlabel("λ")
ax.set_ylabel("|weight|")
ax.set_title("Task 4 – Weight Magnitude vs λ")
ax.legend(fontsize=9)
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
save("task4_l2_regularisation.png")

print("""
  Written answer (Task 4):
  • As λ increases the weight magnitudes shrink towards zero – the model is
    penalised for large weights, so the optimiser trades a small increase in
    training MSE for smaller (simpler) weights.
  • At λ=10 the weights are heavily shrunk and training MSE rises noticeably,
    indicating under-fitting.  The bias term b is unaffected because we do
    not regularise it.
""")

# ===========================================================================
# Task 5 – Extension: Logistic Regression
# ===========================================================================
print("TASK 5 – Logistic Regression (α=0.1, 1000 iterations)")

# binary labels: 1 = "slow" (above-median retrieval time)
y_class = (time > np.median(time)).astype(int)


def sigmoid(z):
    # numerically stable sigmoid
    return np.where(z >= 0,
                    1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))


def logistic_gradient_descent(X, y_bin, alpha, n_iter):
    """
    Logistic regression via gradient descent.

    Returns w, b, losses (cross-entropy), accuracies, X_norm
    """
    n_samples, d = X.shape

    # normalise features
    mu    = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0
    X_norm = (X - mu) / sigma

    w = np.zeros(d)
    b = 0.0

    losses     = []
    accuracies = []

    eps = 1e-12   # prevent log(0)

    for _ in range(n_iter):
        # forward pass
        z     = X_norm @ w + b
        y_hat = sigmoid(z)                            # probabilities

        # cross-entropy loss (equation 5.18)
        loss = -np.mean(y_bin * np.log(y_hat + eps) +
                        (1 - y_bin) * np.log(1 - y_hat + eps))
        losses.append(loss)

        # training accuracy
        preds = (y_hat >= 0.5).astype(int)
        accuracies.append(np.mean(preds == y_bin))

        # gradients (equation 5.16 context)
        residuals = y_hat - y_bin
        grad_w = (1.0 / n_samples) * (X_norm.T @ residuals)
        grad_b = (1.0 / n_samples) * residuals.sum()

        w -= alpha * grad_w
        b -= alpha * grad_b

    return w, b, losses, accuracies, X_norm


w5, b5, losses5, accs5, X_norm5 = logistic_gradient_descent(
    X, y_class, alpha=0.1, n_iter=1000)

final_preds    = (sigmoid(X_norm5 @ w5 + b5) >= 0.5).astype(int)
train_accuracy = np.mean(final_preds == y_class)
print(f"  Final cross-entropy loss : {losses5[-1]:.4f}")
print(f"  Training accuracy        : {train_accuracy * 100:.1f}%")

# --- Plot 4: logistic regression loss curve ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

ax = axes[0]
ax.plot(losses5, color="darkorange", lw=1.5)
ax.set_xlabel("Iteration")
ax.set_ylabel("Cross-Entropy Loss")
ax.set_title("Task 5 – Logistic Regression Loss")
ax.grid(True, alpha=0.3)

# --- Plot 5: training accuracy over iterations ---
ax = axes[1]
ax.plot(accs5, color="seagreen", lw=1.5)
ax.set_xlabel("Iteration")
ax.set_ylabel("Training Accuracy")
ax.set_title("Task 5 – Training Accuracy over Iterations")
ax.set_ylim(0, 1.05)
ax.axhline(train_accuracy, ls="--", color="gray", lw=1,
           label=f"Final acc = {train_accuracy*100:.1f}%")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
save("task5_logistic_regression.png")

# ===========================================================================
# Summary
# ===========================================================================
print("\n" + "=" * 60)
print("ALL PLOTS SAVED:")
for fname in ["task2_loss_curve.png",
              "task3_lr_sensitivity.png",
              "task4_l2_regularisation.png",
              "task5_logistic_regression.png"]:
    print(f"  plots/{fname}")
print("=" * 60)
