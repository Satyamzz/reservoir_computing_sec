"""
Week 2 — Hyperparameter tuning for ESN on Lorenz attractor.
Sweeps spectral_radius, n_reservoir, sparsity, leak_rate.
Metric: Valid Prediction Time (VPT) in Lorenz time units.
"""

import numpy as np
import matplotlib.pyplot as plt
import itertools, time, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from reservoir_computing_sec.esn import ESN

# ──────────────────────────────────────────────
# 1. Lorenz data (shared across all runs)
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
    for _ in range(warmup): s = rk4(s, dt)
    traj = np.zeros((n, 3))
    for i in range(n):
        traj[i] = s
        s = rk4(s, dt)
    return traj

def valid_prediction_time(pred, true, threshold=0.5):
    norms = np.sqrt(np.mean((pred - true)**2, axis=1))
    exceed = np.where(norms > threshold)[0]
    return exceed[0] if len(exceed) else len(pred)

print("Generating Lorenz data...")
data_raw = generate_lorenz()
mu, sigma = data_raw.mean(0), data_raw.std(0)
data = (data_raw - mu) / sigma

inputs  = data[:-1]
targets = data[1:]

TRAIN     = 10000
SEED_LEN  = 500
AUTO_STEPS= 1000
WARMUP    = 100

train_in  = inputs[:TRAIN]
train_tgt = targets[:TRAIN]
test_in   = inputs[TRAIN:TRAIN+SEED_LEN+AUTO_STEPS]
test_tgt  = targets[TRAIN:TRAIN+SEED_LEN+AUTO_STEPS]

def evaluate(params):
    """Train ESN with given params, return VPT in time units."""
    esn = ESN(**params, ridge_alpha=1e-6, random_state=42)
    esn.fit(train_in, train_tgt, warmup=WARMUP)
    seed = test_in[:SEED_LEN]
    pred = esn.predict_autonomous(seed, n_steps=AUTO_STEPS)
    true = test_tgt[SEED_LEN:SEED_LEN+AUTO_STEPS]
    vpt  = valid_prediction_time(pred, true)
    return vpt * 0.01   # convert steps → Lorenz time units

# ──────────────────────────────────────────────
# 2. Individual parameter sweeps
# ──────────────────────────────────────────────
print("\n── Sweeping spectral radius ──")
sr_vals  = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.1]
sr_vpts  = []
for sr in sr_vals:
    v = evaluate(dict(n_reservoir=500, spectral_radius=sr, sparsity=0.1, leak_rate=0.3))
    sr_vpts.append(v)
    print(f"  sr={sr:.2f}  →  VPT={v:.2f} LTU")

print("\n── Sweeping reservoir size ──")
res_vals = [50, 100, 200, 300, 500, 700, 1000]
res_vpts = []
for n in res_vals:
    v = evaluate(dict(n_reservoir=n, spectral_radius=0.9, sparsity=0.1, leak_rate=0.3))
    res_vpts.append(v)
    print(f"  N={n:4d}  →  VPT={v:.2f} LTU")

print("\n── Sweeping leak rate ──")
lr_vals  = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
lr_vpts  = []
for lr in lr_vals:
    v = evaluate(dict(n_reservoir=500, spectral_radius=0.9, sparsity=0.1, leak_rate=lr))
    lr_vpts.append(v)
    print(f"  leak={lr:.1f}  →  VPT={v:.2f} LTU")

print("\n── Sweeping sparsity ──")
sp_vals  = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
sp_vpts  = []
for sp in sp_vals:
    v = evaluate(dict(n_reservoir=500, spectral_radius=0.9, sparsity=sp, leak_rate=0.3))
    sp_vpts.append(v)
    print(f"  sparsity={sp:.2f}  →  VPT={v:.2f} LTU")

# ──────────────────────────────────────────────
# 3. Best config from sweep results
# ──────────────────────────────────────────────
best_sr   = sr_vals[np.argmax(sr_vpts)]
best_res  = res_vals[np.argmax(res_vpts)]
best_lr   = lr_vals[np.argmax(lr_vpts)]
best_sp   = sp_vals[np.argmax(sp_vpts)]

print(f"\n── Best individual params ──")
print(f"  spectral_radius : {best_sr}")
print(f"  n_reservoir     : {best_res}")
print(f"  leak_rate       : {best_lr}")
print(f"  sparsity        : {best_sp}")

print("\n── Evaluating best combined config ──")
best_vpt = evaluate(dict(
    n_reservoir     = best_res,
    spectral_radius = best_sr,
    sparsity        = best_sp,
    leak_rate       = best_lr,
))
print(f"  Combined VPT: {best_vpt:.2f} LTU")

baseline_vpt = evaluate(dict(n_reservoir=500, spectral_radius=0.9, sparsity=0.1, leak_rate=1.0))
print(f"  Baseline VPT: {baseline_vpt:.2f} LTU")

# ──────────────────────────────────────────────
# 4. Plot all sweeps
# ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.patch.set_facecolor('#0f0f0f')
fig.suptitle('ESN hyperparameter sweep — Valid Prediction Time (Lorenz time units)',
             color='white', fontsize=12)

sweep_data = [
    (axes[0,0], sr_vals,  sr_vpts,  'Spectral radius',  '#7F77DD', best_sr),
    (axes[0,1], res_vals, res_vpts, 'Reservoir size N', '#1D9E75', best_res),
    (axes[1,0], lr_vals,  lr_vpts,  'Leak rate α',      '#EF9F27', best_lr),
    (axes[1,1], sp_vals,  sp_vpts,  'Sparsity',         '#D85A30', best_sp),
]

for ax, xvals, yvals, xlabel, color, best in sweep_data:
    ax.set_facecolor('#111')
    ax.plot(xvals, yvals, color=color, lw=2, marker='o', markersize=6)
    ax.axvline(best, color='white', lw=1, linestyle='--', alpha=0.5)
    best_idx = xvals.index(best)
    ax.scatter([best], [yvals[best_idx]], color='white', s=80, zorder=5)
    ax.set_xlabel(xlabel, color='gray', fontsize=10)
    ax.set_ylabel('VPT (LTU)', color='gray', fontsize=10)
    ax.tick_params(colors='gray', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#333')
    ax.annotate(f'best={best}', xy=(best, yvals[best_idx]),
                xytext=(10, -15), textcoords='offset points',
                color='white', fontsize=8)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/esn_tuning.png', dpi=150,
            bbox_inches='tight', facecolor='#0f0f0f')
plt.close()

# ──────────────────────────────────────────────
# 5. Best model — forecast plot
# ──────────────────────────────────────────────
best_esn = ESN(
    n_reservoir     = best_res,
    spectral_radius = best_sr,
    sparsity        = best_sp,
    leak_rate       = best_lr,
    ridge_alpha     = 1e-6,
    random_state    = 42,
)
best_esn.fit(train_in, train_tgt, warmup=WARMUP)
seed      = test_in[:SEED_LEN]
auto_pred = best_esn.predict_autonomous(seed, n_steps=AUTO_STEPS)
auto_true = test_tgt[SEED_LEN:SEED_LEN+AUTO_STEPS]
vpt_steps = valid_prediction_time(auto_pred, auto_true)

fig2, axes2 = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
fig2.patch.set_facecolor('#0f0f0f')
fig2.suptitle(f'Best ESN — autonomous prediction  (VPT = {vpt_steps} steps / {vpt_steps*0.01:.2f} LTU)',
              color='white', fontsize=12)

COLORS = ['#7F77DD', '#1D9E75', '#EF9F27']
VARS   = ['x', 'y', 'z']
for i, (ax, var, col) in enumerate(zip(axes2, VARS, COLORS)):
    ax.set_facecolor('#111')
    t = np.arange(AUTO_STEPS)
    ax.plot(t, auto_true[:, i], lw=1.3, color=col,   label='true')
    ax.plot(t, auto_pred[:, i], lw=1.0, color='white', linestyle='--', alpha=0.8, label='ESN')
    ax.axvline(vpt_steps, color='#D85A30', lw=1.3, linestyle=':', label='VPT' if i==0 else '')
    ax.set_ylabel(var, color=col, fontsize=11)
    ax.tick_params(colors='gray', labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    if i == 0:
        ax.legend(fontsize=9, facecolor='#1a1a1a', labelcolor='white', loc='upper right')

axes2[-1].set_xlabel('timestep', color='gray', fontsize=10)
plt.tight_layout()
plt.savefig('esn_best_forecast.png', dpi=150,
            bbox_inches='tight', facecolor='#0f0f0f')
plt.close()

print(f"\nDone. Best VPT: {vpt_steps} steps ({vpt_steps*0.01:.2f} LTU)")
print("Saved: esn_tuning.png, esn_best_forecast.png")
