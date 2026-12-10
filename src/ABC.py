from src.OASIS import OASIS
import numpy as np


class ABC:
    def __init__(self, *, input_dim,
                 low_in, high_in,
                 low_out=0, high_out=2,
                 observed_data, length_of_stimulate,
                 gamma=0.8, seed=0):
        self.s = input_dim
        self.n = length_of_stimulate  # Số phần tử khởi tạo ban đầu
        self.low_in = np.asarray(low_in, dtype=float)
        self.high_in = np.asarray(high_in, dtype=float)
        self.low_out = np.asarray(low_out, dtype=float)
        self.high_out = np.asarray(high_out, dtype=float)
        self.gamma = gamma
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.observed_data = self._encode(observed_data)
        self.s_obs = self.summary_statictits(self.observed_data)
        self.length_sample = len(self.observed_data)

    @staticmethod
    def _encode(D):
        if isinstance(D, str):
            return np.array([0 if c == 'A' else 1 for c in D])
        return np.asarray(D)

    def stimulate(self, theta):
        """Sinh chuỗi dữ liệu giả lập từ mô hình HMM có nhiễu đo lường."""
        theta_val = float(np.asarray(theta).ravel()[0])
        init_state = self.rng.integers(0, 2)
        switches = self.rng.random(self.length_sample - 1) < theta_val
        hidden_states = np.concatenate(([init_state], (init_state + np.cumsum(switches)) % 2))

        noise = self.rng.random(self.length_sample) > self.gamma
        return (hidden_states + noise) % 2

    def summary_statictits(self, D):
        """Thống kê của một chuỗi D: số lần chuyển trạng thái."""
        return np.array([np.sum(np.diff(D) != 0)], dtype=float)

    def rho(self, theta):
        """F(theta) = ||S_obs - S(D_hat)||, với D_hat sinh từ theta."""
        D_hat = self.stimulate(theta)
        return np.linalg.norm(self.s_obs - self.summary_statictits(D_hat))

    def run_ABC(self, *, n_extra=400, n_samples=10000):
        # Bước 1: Dùng OASIS active learning để dựng siêu phẳng biên
        model = OASIS(
            s=self.s, t=None,
            F=self.rho,
            low_in=self.low_in, high_in=self.high_in,
            low_out=self.low_out, high_out=self.high_out,
            seed=self.seed,
        )
        model.active_learning(
            len_of_initial_sample=self.n,
            len_of_final_sample=self.n + n_extra
        )

        # Bước 2: Rút mẫu ngẫu nhiên từ prior và lọc bằng siêu phẳng vừa học
        candidates = self.rng.uniform(
            low=self.low_in, high=self.high_in, size=(n_samples, self.s)
        )
        preds = model.predict(candidates)
        accepted_thetas = candidates[preds == 1]

        return accepted_thetas, model