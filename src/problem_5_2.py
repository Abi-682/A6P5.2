"""
Problem 5.2 – Gradient Descent for Linear Regression
======================================================
Tasks:
  1. Implement gradient_descent(X, y, alpha, n_iter)
  2. Plot MSE loss curve
  3. Learning-rate sensitivity experiments
  4. L2 regularisation
  5. Extension: logistic regression

Deliverables: plots saved to plots/ and written answers printed to stdout.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – safe on all machines
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold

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

# True relationship (unknown to the model)
time = 1.8 * distance + 0.3 * load + 5.0 * congestion + 10 + np.random.normal(0, 5, n)

X = np.column_stack([distance, load, congestion])
y = time

# ===========================================================================
# Train/test split
# ===========================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training set: {len(X_train)} examples")
print(f"Test set:     {len(X_test)} examples")

# ===========================================================================
# Task 1 – Gradient descent implementation
# ===========================================================================

def gradient_descent(X, y, alpha=0.1, n_iter=1000, lam=0.0):
    """Gradient descent for linear regression with optional L2 regularization."""
    # Normalize features (zero mean, unit variance)
    X_mean = X.mean(axis=0)
    X_std  = X.std(axis=0)
    X_norm = (X - X_mean) / X_std

    N, d = X_norm.shape
    w = np.zeros(d)
    b = 0.0
    losses = []

    for _ in range(n_iter):
        # Predictions and residuals
        y_hat     = X_norm @ w + b
        residuals = y - y_hat

        # MSE Loss (with optional L2 penalty on weights)
        loss = np.mean(residuals**2) + lam * np.sum(w**2)
        losses.append(loss)

        # Gradients (from Equations 5.3.8 and 5.3.9)
        grad_w = -2 / N * (X_norm.T @ residuals) + 2 * lam * w
        grad_b = -2 / N * np.sum(residuals)

        # Update parameters
        w -= alpha * grad_w
        b -= alpha * grad_b

    return w, b, losses, X_mean, X_std


def predict(X_new, w, b, X_mean, X_std):
    """Predict using learned parameters (handles normalization)."""
    X_norm = (X_new - X_mean) / X_std
    return X_norm @ w + b


def cv_mse(X, y, alpha=0.1, n_iter=1000, k=5, lam=0.0):
    """k-fold cross-validation MSE for gradient descent."""
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    fold_mses = []
    for train_idx, val_idx in kf.split(X):
        w_cv, b_cv, _, Xm, Xs = gradient_descent(
            X[train_idx], y[train_idx], alpha, n_iter=n_iter, lam=lam
        )
        y_pred = predict(X[val_idx], w_cv, b_cv, Xm, Xs)
        fold_mses.append(np.mean((y[val_idx] - y_pred) ** 2))
    return np.mean(fold_mses), np.std(fold_mses)


# Run with default settings on the training set
w, b, losses, X_mean, X_std = gradient_descent(
    X_train, y_train, alpha=0.1, n_iter=1000
)

cv_mean, cv_std = cv_mse(X_train, y_train, alpha=0.1, n_iter=1000)
print(f"Final training MSE:   {losses[-1]:.2f}")
print(f"5-fold CV MSE:        {cv_mean:.2f} ± {cv_std:.2f}")
print(f"Weights (normalized): [{w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f}]")
print(f"Bias: {b:.2f}")

# ===========================================================================
# Task 2 – Loss curve
# ===========================================================================
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(losses, color="steelblue", lw=1.5)
ax.set_xlabel("Iteration")
ax.set_ylabel("MSE Loss")
ax.set_title("Gradient Descent Convergence")
ax.grid(True, alpha=0.3)
plt.tight_layout()
save("task2_loss_curve.png")

# ===========================================================================
# Task 3 – Learning rate experiments
# ===========================================================================
alphas = [0.001, 0.01, 0.1, 0.5]

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["steelblue", "darkorange", "green", "red"]


for alpha, color in zip(alphas, colors):
    _, _, losses_lr, _, _ = gradient_descent(X_train, y_train, alpha=alpha, n_iter=500)
    ax.plot(losses_lr, color=color, lw=1.5, label=f"α = {alpha}")

ax.set_yscale("log")
ax.set_xlabel("Iteration")
ax.set_ylabel("MSE Loss")
ax.set_title("Learning Rate Comparison")
ax.legend(fontsize=9)
ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()
save("task3_lr_sensitivity.png")

print("""
Written answer (Task 3):
  • α = 0.001: converges very slowly (still decreasing at iteration 500)
  • α = 0.01:  moderate convergence
  • α = 0.1:   fast convergence, good choice
  • α = 0.5:   oscillates near the minimum
  • α = 1.0 (not shown): diverges immediately – the loss explodes because
    the steps overshoot the minimum, landing on the opposite side with an
    even steeper gradient.
""")

# ===========================================================================
# Task 4 – L2 Regularisation
# ===========================================================================
lambdas = [0, 0.01, 0.1, 1.0, 10.0]
print(f"{'lambda':>8s} {'w_dist':>8s} {'w_load':>8s} {'w_cong':>8s}"
      f"  {'Train MSE':>10s} {'CV MSE':>10s}")
print("-" * 62)

for lam in lambdas:
    # Use a smaller learning rate for large lambda to avoid divergence
    alpha_l = 0.01 if lam >= 10 else 0.1
    w_l, b_l, losses_l, _, _ = gradient_descent(
        X_train, y_train, alpha=alpha_l, n_iter=1000, lam=lam
    )
    # Report MSE without the penalty term
    train_mse = losses_l[-1] - lam * np.sum(w_l**2)
    cv_l, _ = cv_mse(X_train, y_train, alpha=alpha_l, n_iter=1000, lam=lam)
    print(f"  {lam:8.2f} {w_l[0]:8.3f} {w_l[1]:8.3f} {w_l[2]:8.3f}"
          f"  {train_mse:10.2f} {cv_l:10.2f}")

print("""
Written answer (Task 4):
  As λ increases the weights shrink toward zero. At very large λ the model
  effectively ignores the features and predicts the mean of y (high bias,
  low variance).
""")

# ===========================================================================
# Task 5 – Logistic regression extension
# ===========================================================================

def logistic_gd(X, y, alpha=0.1, n_iter=1000):
    """Gradient descent for logistic regression."""
    X_mean = X.mean(axis=0)
    X_std  = X.std(axis=0)
    X_norm = (X - X_mean) / X_std

    N, d = X_norm.shape
    w = np.zeros(d)
    b = 0.0
    losses     = []
    accuracies = []

    for _ in range(n_iter):
        z     = X_norm @ w + b
        y_hat = 1 / (1 + np.exp(-z))  # sigmoid

        # Cross-entropy loss (with numerical stability clip)
        eps        = 1e-15
        y_hat_clip = np.clip(y_hat, eps, 1 - eps)
        loss = -np.mean(y * np.log(y_hat_clip)
                        + (1 - y) * np.log(1 - y_hat_clip))
        losses.append(loss)

        # Accuracy
        preds = (y_hat >= 0.5).astype(int)
        accuracies.append(np.mean(preds == y))

        # Gradients (cross-entropy gradient from Equation 5.3.15)
        grad_w = -1 / N * (X_norm.T @ (y - y_hat))
        grad_b = -1 / N * np.sum(y - y_hat)

        w -= alpha * grad_w
        b -= alpha * grad_b

    return w, b, losses, accuracies


# Create binary labels: above-median retrieval time = "slow" (1)
y_class_train = (y_train > np.median(y_train)).astype(int)
y_class_test  = (y_test  > np.median(y_train)).astype(int)  # use training median

w_log, b_log, log_losses, log_accs = logistic_gd(
    X_train, y_class_train, alpha=0.1, n_iter=1000
)

print(f"Final cross-entropy: {log_losses[-1]:.4f}")
print(f"Training accuracy:   {log_accs[-1]:.3f}")

# Test accuracy
X_test_norm = (X_test - X_train.mean(axis=0)) / X_train.std(axis=0)
y_test_pred = (1 / (1 + np.exp(-(X_test_norm @ w_log + b_log))) >= 0.5).astype(int)
test_acc = np.mean(y_test_pred == y_class_test)
print(f"Test accuracy:       {test_acc:.3f}")

# Logistic regression plots
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

ax = axes[0]
ax.plot(log_losses, color="darkorange", lw=1.5)
ax.set_xlabel("Iteration")
ax.set_ylabel("Cross-Entropy Loss")
ax.set_title("Logistic Regression: Loss")
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.plot(log_accs, color="red", lw=1.5)
ax.set_xlabel("Iteration")
ax.set_ylabel("Accuracy")
ax.set_title("Logistic Regression: Accuracy")
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)

plt.tight_layout()
save("task5_logistic_regression.png")

# ===========================================================================
# Final evaluation on held-out test set
# ===========================================================================
# Linear regression: evaluate best model on test set
y_test_pred_lin = predict(X_test, w, b, X_mean, X_std)
test_mse = np.mean((y_test - y_test_pred_lin) ** 2)
print(f"Linear regression test MSE:        {test_mse:.2f}")
print(f"Logistic regression test accuracy: {test_acc:.3f}")

# ===========================================================================
# Summary
# ===========================================================================
print("\n" + "=" * 60)
print("ALL PLOTS SAVED:")
for fname in ["task2_loss_curve.png",
              "task3_lr_sensitivity.png",
              "task5_logistic_regression.png"]:
    print(f"  plots/{fname}")
print("=" * 60)

