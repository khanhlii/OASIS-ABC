import time
import numpy as np
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC


class OASIS:
    """Thuật toán OASIS (Active Learning + RBF-SVM + SLSQP) cho bài toán Set Inversion."""

    def __init__(
        self,
        *,
        input_dim,
        F,
        low_in,
        high_in,
        low_out,
        high_out,
        C=10.0,
        gamma="scale",
        seed=0,
    ):
        """
        Khởi tạo các tham số đầu vào bao gồm:
        input_dim: chiều đầu vào
        F: hàm từ R^(input_dim) -> R^(t)
        low_out, high_out: khoảng giá trị của tập đích
        low_in, high_in: khoảng giá trị của tập đầu vào
        C: tham số soft-margin của SVM (mặc định 10.0 cho bài toán tất định; dùng nhỏ hơn khi có nhiễu nhãn)
        gamma: hệ số kernel RBF ('scale', 'auto' hoặc float dương)
        seed: hạt giống cho bộ sinh số ngẫu nhiên
        """
        self.s = input_dim
        self.F = F
        self.C = C
        self.gamma = gamma
        self.seed = seed
        self.svm_classifier = SVC(kernel="rbf", C=self.C, gamma=self.gamma)
        self.prob_classifier = None
        self._pos_class_idx = 1
        self.X_train = []
        self.Y_train = []
        self.low_in = np.asarray(low_in, dtype=float)
        self.high_in = np.asarray(high_in, dtype=float)
        self.low_out = np.asarray(low_out, dtype=float)
        self.high_out = np.asarray(high_out, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.execution_time = None
        self.calibration_time = None
        self.evaluation_time = None
        self.n_evals = 0
        self.n_support_vectors_ = 0

    def _is_inside(self, vector_x):
        """Kiểm tra F(x) có nằm trong [low_out, high_out] không (không tăng n_evals)."""
        y = np.asarray(self.F(vector_x))
        return bool(np.all(self.low_out <= y) and np.all(y <= self.high_out))

    def phi(self, vector_x):
        """Trả về 1 nếu F(x) nằm trong [low_out, high_out], ngược lại -1."""
        self.n_evals += 1
        return 1 if self._is_inside(vector_x) else -1

    def value_of_manifold(self, list_of_vector_x):
        """Tính giá trị hàm quyết định Psi_n(x) của SVM hiện tại tại một điểm."""
        return float(
            self.svm_classifier.decision_function(
                np.asarray(list_of_vector_x, dtype=float).reshape(1, -1)
            )[0]
        )

    def _build_rbf_constraint(self):
        """Tạo cặp hàm mục tiêu ràng buộc Psi_n(x)=0 và gradient giải tích để tăng tốc SLSQP."""
        sv = self.svm_classifier.support_vectors_
        dual = self.svm_classifier.dual_coef_[0]
        intercept = float(self.svm_classifier.intercept_[0])
        gamma_val = float(self.svm_classifier._gamma)

        def fun(x):
            x_arr = np.asarray(x, dtype=float)
            diff = sv - x_arr
            sq_dist = np.einsum("ij,ij->i", diff, diff)
            return float(np.dot(dual, np.exp(-gamma_val * sq_dist)) + intercept)
        suadfu
        oiajsifg
        asdifnwg
        aoudfg
        oqienr
        aosng
        qoiwrma
        oqiwng
        aoiurgn
        oqiwe
        oivmn
        onorighq
        oauubv
        oaisngao
        owkbw
        alsdjfi
        cnaush
        aosudfnq
        asjdfho
        aoheu
        knonvq
        asoinq
        ajsduq
        oasidp
        jvanos
        aksdufy
        ajsdbay
        npaheu
        oauvavy
        ahsvbiq
        sjdnvuaiue
        usuwnj
        cnaiusfn
        iaushasdf
        niuan
        ajnsofu
        jbva
        def jac(x):
            x_arr = np.asarray(x, dtype=float)
            diff = sv - x_arr
            sq_dist = np.einsum("ij,ij->i", diff, diff)
            weights = dual * np.exp(-gamma_val * sq_dist)
            return 2.0 * gamma_val * np.einsum("i,ij->j", weights, diff)

        return {"type": "eq", "fun": fun, "jac": jac}

    def _fit_platt_calibrator(self, X_arr, y_arr):
        """Hiệu chỉnh xác suất bằng Platt scaling đúng 1 lần sau khi kết thúc active learning."""
        t0 = time.perf_counter()
        n_pos = int(np.sum(y_arr == 1))
        n_neg = int(np.sum(y_arr == -1))
        min_count = min(n_pos, n_neg)
        if min_count < 2:
            self.prob_classifier = None
            self.calibration_time = time.perf_counter() - t0
            return

        cv_folds = min(5, min_count)
        base_svc = SVC(kernel="rbf", C=self.C, gamma=self.gamma)
        calibrator = CalibratedClassifierCV(
            base_svc, method="sigmoid", cv=cv_folds, ensemble=False
        )
        calibrator.fit(X_arr, y_arr)
        self.prob_classifier = calibrator
        self._pos_class_idx = list(calibrator.classes_).index(1)
        self.calibration_time = time.perf_counter() - t0

    def active_learning(
        self,
        *,
        len_of_initial_sample,
        len_of_final_sample,
        batch_size=1,
        calibrate=True,
    ):
        """Fit model SVM sau đó thực thi active learning để tìm điểm nằm trên biên Psi_n(x) = 0."""
        if batch_size < 1:
            raise ValueError("batch_size phải >= 1")

        start_time = time.perf_counter()
        n = len_of_initial_sample
        N = len_of_final_sample
        self.n_evals = 0
        self.prob_classifier = None

        initial_sample = list(
            self.rng.uniform(low=self.low_in, high=self.high_in, size=(n, self.s))
        )
        label_initial = [self.phi(x) for x in initial_sample]
        self.X_train, self.Y_train = initial_sample, label_initial

        # Đảm bảo có đủ cả 2 nhãn (+1 và -1) trước khi fit SVC lần đầu
        while len(set(self.Y_train)) < 2 and n < max(N, len_of_initial_sample + 500):
            extra_x = self.rng.uniform(low=self.low_in, high=self.high_in, size=(self.s,))
            self.X_train.append(extra_x)
            self.Y_train.append(self.phi(extra_x))
            n += 1

        bounds = list(zip(self.low_in, self.high_in))
        while n < N and len(set(self.Y_train)) >= 2:
            self.svm_classifier.fit(self.X_train, self.Y_train)
            constraints = self._build_rbf_constraint()
            k_batch = min(batch_size, N - n)

            new_points = []
            for _ in range(k_batch):
                x0 = self.rng.uniform(low=self.low_in, high=self.high_in, size=(self.s,))
                opt_result = minimize(
                    lambda x, x_ref=x0: np.linalg.norm(x - x_ref),
                    x0,
                    bounds=bounds,
                    method="SLSQP",
                    constraints=constraints,
                )
                new_points.append(opt_result.x)

            for x_star in new_points:
                self.X_train.append(x_star)
                self.Y_train.append(self.phi(x_star))
                n += 1

        X_arr = np.asarray(self.X_train, dtype=float)
        y_arr = np.asarray(self.Y_train)
        if len(set(self.Y_train)) >= 2:
            self.svm_classifier.fit(X_arr, y_arr)
            self.n_support_vectors_ = len(self.svm_classifier.support_)
            if calibrate:
                self._fit_platt_calibrator(X_arr, y_arr)
        else:
            self.n_support_vectors_ = 0
            self.calibration_time = 0.0

        self.execution_time = time.perf_counter() - start_time

    def predict(self, list_of_vector_x):
        """Dự đoán nhãn (+1 / -1) cho một điểm hoặc nhiều điểm."""
        return self.svm_classifier.predict(np.atleast_2d(list_of_vector_x))

    def evaluate(self, n_test=10000, seed=123):
        """Đo độ chính xác phân loại biên trên điểm ngẫu nhiên mới trong Omega."""
        start_time = time.perf_counter()
        rng = np.random.default_rng(seed)
        X_test = rng.uniform(self.low_in, self.high_in, size=(n_test, self.s))
        y_true = np.array([1 if self._is_inside(x) else -1 for x in X_test])
        y_pred = self.predict(list_of_vector_x=X_test)
        self.evaluation_time = time.perf_counter() - start_time
        return float(np.mean(y_true == y_pred))

    def predict_proba(self, list_of_vector_x):
        """Dự đoán xác suất hậu nghiệm P(y=+1 | x) đã hiệu chỉnh bằng Platt scaling."""
        X_arr = np.atleast_2d(list_of_vector_x)
        if self.prob_classifier is not None:
            return self.prob_classifier.predict_proba(X_arr)[:, self._pos_class_idx]
        decision_values = self.svm_classifier.decision_function(X_arr)
        return 1.0 / (1.0 + np.exp(-np.clip(decision_values, -500.0, 500.0)))
