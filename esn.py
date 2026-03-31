"""
Reservoir Computing — Echo State Network (ESN)
Built from scratch with NumPy only.
"""

import numpy as np


class ESN:
    def __init__(
        self,
        n_reservoir=500,     # reservoir size
        spectral_radius=0.9, # must be < 1 for echo state property
        sparsity=0.1,        # fraction of non-zero connections
        input_scaling=1.0,   # scales Win
        leak_rate=1.0,       # alpha: 1.0 = no leaking, 0.0 = full memory
        ridge_alpha=1e-6,    # regularization for ridge regression
        random_state=42,
    ):
        self.n_reservoir     = n_reservoir
        self.spectral_radius = spectral_radius
        self.sparsity        = sparsity
        self.input_scaling   = input_scaling
        self.leak_rate       = leak_rate
        self.ridge_alpha     = ridge_alpha
        self.rng             = np.random.RandomState(random_state)

        self.Win  = None  # input weights   — shape (N, input_dim)
        self.W    = None  # reservoir matrix — shape (N, N), frozen
        self.Wout = None  # output weights   — shape (output_dim, N), trained

    # ──────────────────────────────────────────
    # 1. Build frozen random reservoir
    # ──────────────────────────────────────────
    def _build_reservoir(self, input_dim):
        N = self.n_reservoir

        # Input weights: uniform [-1, 1], scaled
        self.Win = self.rng.uniform(-1, 1, (N, input_dim)) * self.input_scaling

        # Reservoir weights: sparse random matrix
        W = self.rng.uniform(-1, 1, (N, N))
        # Apply sparsity mask
        mask = self.rng.rand(N, N) > self.sparsity
        W[mask] = 0.0

        # Scale to desired spectral radius
        eigvals = np.linalg.eigvals(W)
        sr = np.max(np.abs(eigvals))
        if sr > 0:
            W = W * (self.spectral_radius / sr)

        self.W = W

    # ──────────────────────────────────────────
    # 2. Run input through reservoir → collect states
    # ──────────────────────────────────────────
    def _run_reservoir(self, inputs, warmup=100):
        """
        inputs : (T, input_dim)
        returns: (T - warmup, N)  — reservoir states after warmup
        """
        T = inputs.shape[0]
        N = self.n_reservoir
        x = np.zeros(N)  # initial state

        states = []
        for t in range(T):
            # Core update equation:
            # x(t) = (1-α)·x(t-1) + α·tanh(W·x(t-1) + Win·u(t))
            x_new = np.tanh(self.W @ x + self.Win @ inputs[t])
            x = (1 - self.leak_rate) * x + self.leak_rate * x_new

            if t >= warmup:
                states.append(x.copy())

        return np.array(states)  # (T - warmup, N)

    # ──────────────────────────────────────────
    # 3. Train — ridge regression on states → targets
    # ──────────────────────────────────────────
    def fit(self, inputs, targets, warmup=100):
        """
        inputs  : (T, input_dim)
        targets : (T, output_dim)  — what we want to predict
        """
        input_dim = inputs.shape[1]
        self._build_reservoir(input_dim)

        print(f"Running reservoir (T={len(inputs)}, N={self.n_reservoir}, warmup={warmup})...")
        X = self._run_reservoir(inputs, warmup=warmup)  # (T-warmup, N)
        Y = targets[warmup:]                            # (T-warmup, output_dim)

        print(f"Fitting Wout via ridge regression on state matrix {X.shape}...")
        # Wout = Y^T X (X^T X + λI)^-1
        # Equivalently (numerically stable):
        A = X.T @ X + self.ridge_alpha * np.eye(self.n_reservoir)
        B = X.T @ Y
        self.Wout = np.linalg.solve(A, B).T  # (output_dim, N)

        train_pred = (self.Wout @ X.T).T
        mse = np.mean((train_pred - Y) ** 2)
        print(f"Train MSE: {mse:.6f}")
        return self

    # ──────────────────────────────────────────
    # 4. Predict — teacher-forced (one-step ahead)
    # ──────────────────────────────────────────
    def predict(self, inputs, warmup=100):
        """
        Standard one-step-ahead prediction.
        Uses ground truth as input at each step (teacher forcing).
        """
        X = self._run_reservoir(inputs, warmup=warmup)
        return (self.Wout @ X.T).T  # (T-warmup, output_dim)

    # ──────────────────────────────────────────
    # 5. Autonomous / generative prediction
    # ──────────────────────────────────────────
    def predict_autonomous(self, seed_input, n_steps, warmup=100):
        """
        Free-running prediction — ESN feeds its own output back as input.
        This is the hard test: can it sustain the attractor dynamics?

        seed_input : (T_seed, input_dim) — used to warm up the reservoir
        n_steps    : how many steps to predict autonomously
        """
        # Warm up on seed
        N = self.n_reservoir
        x = np.zeros(N)
        for t in range(len(seed_input)):
            x_new = np.tanh(self.W @ x + self.Win @ seed_input[t])
            x = (1 - self.leak_rate) * x + self.leak_rate * x_new

        # Now run freely
        preds = []
        u = self.Wout @ x  # first output becomes next input

        for _ in range(n_steps):
            x_new = np.tanh(self.W @ x + self.Win @ u)
            x = (1 - self.leak_rate) * x + self.leak_rate * x_new
            u = self.Wout @ x
            preds.append(u.copy())

        return np.array(preds)  # (n_steps, output_dim)
