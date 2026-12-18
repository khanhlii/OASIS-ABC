import time
import numpy as np
from src.OASIS import OASIS


class ABC:
    """Thuật toán ABC Rejection kết hợp lọc mềm OASIS và kiểm định lại bằng mô phỏng."""

    def __init__(
        self,
        *,
        input_dim,
        low_in,
        high_in,
        low_out=0,
        high_out=2,
        observed_data,
        length_of_stimulate,
        gamma=0.8,
        seed=0,
    ):
        self.s = input_dim
        self.n = length_of_stimulate  # Số điểm khởi tạo ban đầu cho OASIS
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

        self.model = None
        self.execution_time_ABC = None
        self.execution_time_OASIS = None
        self.execution_time = None
        self.n_sim_calls = 0
        self.n_sim_calls_train = 0
        self.n_sim_calls_inference = 0
        self.pass_rate = None
        self.acceptance_rate = None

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
        hidden_states = np.concatenate(
            ([init_state], (init_state + np.cumsum(switches)) % 2)
        )
        noise = self.rng.random(self.length_sample) > self.gamma
        return (hidden_states + noise) % 2

    def summary_statistics(self, D):
        """Thống kê của một chuỗi D: số lần chuyển trạng thái."""
        return np.array([np.sum(np.diff(D) != 0)], dtype=float)

    # Giữ tương thích ngược với tên hàm cũ
    summary_statictits = summary_statistics

    def rho(self, theta):
        """F(theta) = ||S_obs - S(D_hat)||, với D_hat sinh từ theta."""
        D_hat = self.stimulate(theta)
        return float(np.linalg.norm(self.s_obs - self.summary_statistics(D_hat)))

    def train_oasis(
        self,
        *,
        n_extra=400,
        C=0.5,
        oasis_gamma="scale",
        batch_size=1,
        calibrate=True,
    ):
        """Huấn luyện mô hình OASIS (pha offline) trên hàm khoảng cách nhiễu rho(theta)."""
        self.n_sim_calls = 0
        model = OASIS(
            input_dim=self.s,
            F=self.rho,
            low_in=self.low_in,
            high_in=self.high_in,
            low_out=self.low_out,
            high_out=self.high_out,
            C=C,
            gamma=oasis_gamma,
            seed=self.seed,
        )
        model.active_learning(
            len_of_initial_sample=self.n,
            len_of_final_sample=self.n + n_extra,
            batch_size=batch_size,
            calibrate=calibrate,
        )
        self.model = model
        self.execution_time_OASIS = model.execution_time
        self.n_sim_calls_train = self.n_sim_calls
        return model

    def _filter_and_verify(self, candidates, *, model, tau):
        """Lọc mềm theo xác suất hậu nghiệm SVM (probs >= tau) rồi kiểm định lại bằng rho."""
        probs = model.predict_proba(candidates)
        filtered = candidates[probs >= tau]
        accepted = [
            theta
            for theta in filtered
            if self.low_out <= self.rho(theta) <= self.high_out
        ]
        return len(filtered), accepted

    def run_ABC(
        self,
        *,
        n_extra=400,
        n_samples=10000,
        C=0.5,
        oasis_gamma="scale",
        tau=0.05,
        oasis_batch_size=1,
    ):
        """Huấn luyện OASIS rồi chạy ABC Rejection có lọc mềm và kiểm định lại."""
        model = self.train_oasis(
            n_extra=n_extra,
            C=C,
            oasis_gamma=oasis_gamma,
            batch_size=oasis_batch_size,
            calibrate=True,
        )

        calls_before_inf = self.n_sim_calls
        start_time = time.perf_counter()
        candidates = self.rng.uniform(
            low=self.low_in, high=self.high_in, size=(n_samples, self.s)
        )
        n_filtered, accepted = self._filter_and_verify(candidates, model=model, tau=tau)
        end_time = time.perf_counter()

        self.execution_time_ABC = end_time - start_time
        self.execution_time = self.execution_time_OASIS + self.execution_time_ABC
        self.n_sim_calls_inference = self.n_sim_calls - calls_before_inf
        self.pass_rate = n_filtered / max(n_samples, 1)
        self.acceptance_rate = len(accepted) / max(n_samples, 1)

        accepted_arr = (
            np.asarray(accepted, dtype=float).reshape(-1, self.s)
            if accepted
            else np.empty((0, self.s), dtype=float)
        )
        return accepted_arr, model

    def run_anytime(
        self,
        *,
        total_samples=50000,
        batch_size=1000,
        tau=0.05,
        model=None,
        n_extra=400,
        C=0.5,
        oasis_gamma="scale",
    ):
        """
        Chạy pha inference theo từng batch liên tục để ghi nhận đường hội tụ theo thời gian thực.
        Nếu chưa truyền `model`, sẽ tự huấn luyện OASIS trước khi đo pha inference.
        Trả về `(all_accepted_thetas, history)`.
        """
        if model is None:
            model = self.train_oasis(
                n_extra=n_extra, C=C, oasis_gamma=oasis_gamma, calibrate=True
            )
        else:
            self.model = model
            self.execution_time_OASIS = model.execution_time or 0.0
            self.n_sim_calls_train = getattr(model, "n_evals", 0)

        train_time = float(self.execution_time_OASIS or 0.0)
        train_calls = int(self.n_sim_calls_train or 0)
        calls_before_inf = self.n_sim_calls

        all_accepted = []
        history = []
        n_done = 0
        n_filtered_total = 0
        start_time = time.perf_counter()

        while n_done < total_samples:
            cur_batch = min(batch_size, total_samples - n_done)
            candidates = self.rng.uniform(
                low=self.low_in, high=self.high_in, size=(cur_batch, self.s)
            )
            n_filt, batch_acc = self._filter_and_verify(
                candidates, model=model, tau=tau
            )
            all_accepted.extend(batch_acc)
            n_done += cur_batch
            n_filtered_total += n_filt
            elapsed = time.perf_counter() - start_time
            inf_calls = self.n_sim_calls - calls_before_inf

            history.append(
                {
                    "n_candidates": n_done,
                    "elapsed_time": elapsed,
                    "total_elapsed_time": train_time + elapsed,
                    "n_sim_calls_inf": inf_calls,
                    "n_sim_calls_total": train_calls + inf_calls,
                    "n_filtered": n_filtered_total,
                    "n_accepted": len(all_accepted),
                }
            )

        self.execution_time_ABC = history[-1]["elapsed_time"] if history else 0.0
        self.execution_time = train_time + self.execution_time_ABC
        self.n_sim_calls_inference = self.n_sim_calls - calls_before_inf
        self.pass_rate = n_filtered_total / max(total_samples, 1)
        self.acceptance_rate = len(all_accepted) / max(total_samples, 1)

        accepted_arr = (
            np.asarray(all_accepted, dtype=float).reshape(-1, self.s)
            if all_accepted
            else np.empty((0, self.s), dtype=float)
        )
        return accepted_arr, history