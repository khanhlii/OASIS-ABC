import time
import numpy as np



class Pure_ABCRejection:
    """Thuật toán ABC Rejection thuần túy (không dùng siêu phẳng OASIS)."""

    def __init__(self, *, input_dim, low_in, high_in,
                 low_out=0, high_out=2,
                 observed_data, gamma=0.8, seed=0):
        self.s = input_dim
        self.low_in = np.asarray(low_in, dtype=float)
        self.high_in = np.asarray(high_in, dtype=float)
        self.low_out = np.asarray(low_out, dtype=float)
        self.high_out = np.asarray(high_out, dtype=float)
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

        self.observed_data = self._encode(observed_data)
        self.s_obs = self.summary_statistics(self.observed_data)
        self.length_sample = len(self.observed_data)
        self.execution_time = None

    @staticmethod
    def _encode(D):
        if isinstance(D, str):
            return np.array([0 if c == 'A' else 1 for c in D])
        return np.asarray(D)

    def stimulate(self, theta):
        theta_val = float(np.asarray(theta).ravel()[0])
        init_state = self.rng.integers(0, 2)
        switches = self.rng.random(self.length_sample - 1) < theta_val
        hidden = np.concatenate(([init_state], (init_state + np.cumsum(switches)) % 2))
        noise = self.rng.random(self.length_sample) > self.gamma
        return (hidden + noise) % 2

    def summary_statistics(self, D):
        return np.array([np.sum(np.diff(D) != 0)], dtype=float)

    def rho(self, theta):
        D_hat = self.stimulate(theta)
        return np.linalg.norm(self.s_obs - self.summary_statistics(D_hat))

    def run(self, n_samples=10000):
        """Chạy mô phỏng thật cho toàn bộ n_samples rút từ prior."""
        start = time.time()
        candidates = self.rng.uniform(self.low_in, self.high_in, size=(n_samples, self.s))
        accepted = [
            theta for theta in candidates
            if self.low_out <= self.rho(theta) <= self.high_out
        ]
        self.execution_time = time.time() - start
        return np.asarray(accepted)