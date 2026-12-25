import time
import numpy as np
from src.metrics import SplitHalfW1Tracker


class Pure_ABCRejection:
    """Thuật toán ABC Rejection thuần túy (không dùng siêu phẳng OASIS)."""

    def __init__(
        self,
        *,
        input_dim,
        low_in,
        high_in,
        low_out=0,
        high_out=2,
        observed_data,
        gamma=0.8,
        seed=0,
    ):
        self.s = input_dim
        self.low_in = np.asarray(low_in, dtype=float)
        self.high_in = np.asarray(high_in, dtype=float)
        self.low_out = np.asarray(low_out, dtype=float)
        self.high_out = np.asarray(high_out, dtype=float)
        self.gamma = gamma
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.observed_data = self._encode(observed_data)
        self.s_obs = self.summary_statistics(self.observed_data)
        self.length_sample = len(self.observed_data)
        self.execution_time = None
        self.eval_overhead_time = 0.0
        self.n_sim_calls = 0
        self.acceptance_rate = None
        self.stopped_early = False
        self.final_split_w1 = None
        self.history = []

    @staticmethod
    def _encode(D):
        if isinstance(D, str):
            return np.array([0 if c == "A" else 1 for c in D])
        return np.asarray(D)

    def stimulate(self, theta):
        """Sinh chuỗi dữ liệu giả lập từ mô hình HMM có nhiễu đo lường."""
        self.n_sim_calls += 1
        theta_val = float(np.asarray(theta).ravel()[0])
        init_state = self.rng.integers(0, 2)
        switches = self.rng.random(self.length_sample - 1) < theta_val
        hidden = np.concatenate(([init_state], (init_state + np.cumsum(switches)) % 2))
        noise = self.rng.random(self.length_sample) > self.gamma
        return (hidden + noise) % 2

    def summary_statistics(self, D):
        """Thống kê của một chuỗi D: số lần chuyển trạng thái."""
        return np.array([np.sum(np.diff(D) != 0)], dtype=float)

    def rho(self, theta):
        """F(theta) = ||S_obs - S(D_hat)||, với D_hat sinh từ theta."""
        D_hat = self.stimulate(theta)
        return float(np.linalg.norm(self.s_obs - self.summary_statistics(D_hat)))

    def run_fixed(self, n_samples=10000):
        """Chạy mô phỏng thật 1 batch cố định `n_samples` rút từ prior (không overhead dừng sớm)."""
        self.n_sim_calls = 0
        start = time.perf_counter()
        candidates = self.rng.uniform(
            self.low_in, self.high_in, size=(n_samples, self.s)
        )
        accepted = [
            theta
            for theta in candidates
            if self.low_out <= self.rho(theta) <= self.high_out
        ]
        self.eval_overhead_time = 0.0
        self.execution_time = time.perf_counter() - start
        self.acceptance_rate = len(accepted) / max(n_samples, 1)
        self.stopped_early = False
        self.final_split_w1 = None
        self.history = []
        return (
            np.asarray(accepted, dtype=float).reshape(-1, self.s)
            if accepted
            else np.empty((0, self.s), dtype=float)
        )

    run = run_fixed

    def run_adaptive(
        self,
        *,
        max_samples=150_000,
        batch_size=3_000,
        stop_tol=None,
        patience=2,
        min_accepted=400,
        check_growth=0.15,
        total_samples=None,
    ):
        """Chạy ABC Rejection theo từng batch liên tục với cơ chế tự dừng Split-half W1."""
        if total_samples is not None:
            max_samples = total_samples

        self.n_sim_calls = 0
        tracker = (
            SplitHalfW1Tracker(
                low_in=self.low_in,
                high_in=self.high_in,
                stop_tol=stop_tol,
                patience=patience,
                min_accepted=min_accepted,
                check_growth=check_growth,
                seed=self.seed,
            )
            if stop_tol is not None or min_accepted is not None
            else None
        )

        all_accepted = []
        history = []
        n_done = 0
        eval_overhead = 0.0
        stopped_early = False
        last_w1 = None
        start = time.perf_counter()

        while n_done < max_samples:
            cur_batch = min(batch_size, max_samples - n_done)
            candidates = self.rng.uniform(
                self.low_in, self.high_in, size=(cur_batch, self.s)
            )
            batch_acc = [
                theta
                for theta in candidates
                if self.low_out <= self.rho(theta) <= self.high_out
            ]
            all_accepted.extend(batch_acc)
            n_done += cur_batch

            if tracker is not None:
                t_chk = time.perf_counter()
                last_w1, should_stop = tracker.update_and_check(batch_acc)
                eval_overhead += time.perf_counter() - t_chk
            else:
                should_stop = False

            elapsed = (time.perf_counter() - start) - eval_overhead
            stopped_early = bool(should_stop)
            history.append(
                {
                    "n_candidates": n_done,
                    "elapsed_time": elapsed,
                    "total_elapsed_time": elapsed,
                    "n_sim_calls_inf": self.n_sim_calls,
                    "n_sim_calls_total": self.n_sim_calls,
                    "n_accepted": len(all_accepted),
                    "split_w1": last_w1,
                    "stopped_early": stopped_early,
                }
            )
            if should_stop:
                break

        self.eval_overhead_time = eval_overhead
        self.execution_time = history[-1]["elapsed_time"] if history else 0.0
        self.acceptance_rate = len(all_accepted) / max(n_done, 1)
        self.stopped_early = stopped_early
        self.final_split_w1 = last_w1
        self.history = history
        accepted_arr = (
            np.asarray(all_accepted, dtype=float).reshape(-1, self.s)
            if all_accepted
            else np.empty((0, self.s), dtype=float)
        )
        return accepted_arr, history

    run_anytime = run_adaptive
