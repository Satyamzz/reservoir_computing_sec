"""
Train and evaluate the ESN on the Lorenz attractor.
Run this after esn.py is in the same directory.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from reservoir_computing_sec.esn import ESN


# ──────────────────────────────────────────────
# 1. Generate Lorenz data
# ──────────────────────────────────────────────
SIGMA, RHO, BETA = 10.0, 28.0, 8/3

def lorenz_deriv(s):
    x, y, z = s
    return np.array([SIGMA*(y-x), x*(RHO-z)-y, x*y-BETA*z])

def rk4(s, dt=0.01):
    k1 = lorenz_deriv(s)
    k2 = lorenz_deriv(s + .5*dt*k1)
    k3 = lorenz_deriv(s + .5*dt*k2)
    k4 = lorenz_deriv(s + dt*k3)
    return s + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

def generate_lorenz(n=20000, dt=0.01, warmup=2000):
    s = np.array([1., 1., 1.])
    for _ in range(warmup):
        s = rk4(s, dt)
    traj = np.zeros((n, 3))
    for i in range(n):
        traj[i] = s
        s = rk4(s, dt)
    return traj

print("Generating Lorenz data...")
data = generate_lorenz()

# Normalize
mu, sigma = data.mean(0), data.std(0)
data = (data - mu) / sigma

# Train/test split: input = u(t), target = u(t+1)
inputs  = data[:-1]   # (19999, 3)
targets = data[1:]    # (19999, 3)

TRAIN = 10000
TEST  = 5000

train_in, train_tgt = inputs[:TRAIN],          targets[:TRAIN]
test_in,  test_tgt  = inputs[TRAIN:TRAIN+TEST], targets[TRAIN:TRAIN+TEST]

print(f"Train: {train_in.shape}  Test: {test_in.shape}")


# ──────────────────────────────────────────────
# 2. Build & train ESN
# ──────────────────────────────────────────────
esn = ESN(
    n_reservoir     = 500,
    spectral_radius = 0.9,
    sparsity        = 0.1,
    input_scaling   = 1.0,
    leak_rate       = 0.3,
    ridge_alpha     = 1e-6,
    random_state    = 42,
)

esn.fit(train_in, train_tgt, warmup=100)


# ──────────────────────────────────────────────
# 3. One-step-ahead prediction on test set
# ──────────────────────────────────────────────
WARMUP = 100
pred_test = esn.predict(test_in, warmup=WARMUP)
true_test = test_tgt[WARMUP:]

mse  = np.mean((pred_test - true_test)**2)
rmse = np.sqrt(mse)
print(f"\nTest  MSE : {mse:.6f}")
print(f"Test RMSE : {rmse:.6f}")


# ──────────────────────────────────────────────
# 4. Autonomous (free-run) prediction
# ──────────────────────────────────────────────
SEED_LEN   = 500   # steps to warm up reservoir before free-running
AUTO_STEPS = 1000  # steps to predict autonomously

seed = test_in[:SEED_LEN]
auto_pred = esn.predict_autonomous(seed, n_steps=AUTO_STEPS)
auto_true = test_tgt[SEED_LEN : SEED_LEN + AUTO_STEPS]


# ──────────────────────────────────────────────
# 5. Valid Prediction Time (VPT)
#    How many steps before the forecast diverges?
#    Threshold: normalised RMSE > 0.5
# ──────────────────────────────────────────────
def valid_prediction_time(pred, true, threshold=0.5):
    norms = np.sqrt(np.mean((pred - true)**2, axis=1))
    exceed = np.where(norms > threshold)[0]
    return exceed[0] if len(exceed) else len(pred)

vpt = valid_prediction_time(auto_pred, auto_true)
print(f"\nValid Prediction Time : {vpt} steps  ({vpt * 0.01:.2f} Lorenz time units)")


# ──────────────────────────────────────────────
# 6. Plot results
# ──────────────────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
fig.patch.set_facecolor('#0f0f0f')
fig.suptitle('Echo State Network — Lorenz forecasting', color='white', fontsize=13, y=0.98)

COLORS = {'x': '#7F77DD', 'y': '#1D9E75', 'z': '#EF9F27'}
VARS   = ['x', 'y', 'z']
SHOW   = 300   # steps to show in one-step plots

# Left column: one-step-ahead
for i, var in enumerate(VARS):
    ax = axes[i, 0]
    ax.set_facecolor('#111')
    t = np.arange(SHOW)
    ax.plot(t, true_test[:SHOW, i], lw=1.2, color=COLORS[var], label='true')
    ax.plot(t, pred_test[:SHOW, i], lw=1.0, color='white', alpha=0.7,
            linestyle='--', label='predicted')
    ax.set_ylabel(var, color=COLORS[var], fontsize=11)
    ax.tick_params(colors='gray', labelsize=7)
    if i == 0:
        ax.set_title('One-step-ahead prediction', color='white', fontsize=10)
        ax.legend(fontsize=8, facecolor='#1a1a1a', labelcolor='white')

# Right column: autonomous prediction
for i, var in enumerate(VARS):
    ax = axes[i, 1]
    ax.set_facecolor('#111')
    t = np.arange(AUTO_STEPS)
    ax.plot(t, auto_true[:, i], lw=1.2, color=COLORS[var], label='true')
    ax.plot(t, auto_pred[:, i], lw=1.0, color='white', alpha=0.7,
            linestyle='--', label='ESN free-run')
    # Mark VPT
    ax.axvline(vpt, color='#D85A30', lw=1.2, linestyle=':', alpha=0.8)
    ax.tick_params(colors='gray', labelsize=7)
    ax.set_ylabel(var, color=COLORS[var], fontsize=11)
    if i == 0:
        ax.set_title(f'Autonomous prediction  (VPT={vpt} steps)', color='white', fontsize=10)
        ax.legend(fontsize=8, facecolor='#1a1a1a', labelcolor='white')
    if i == 2:
        ax.set_xlabel('timestep', color='gray', fontsize=9)

plt.tight_layout()
plt.savefig('esn_lorenz.png', dpi=150,
            bbox_inches='tight', facecolor='#0f0f0f')
plt.close()
print("\nPlot saved to esn_lorenz.png")
