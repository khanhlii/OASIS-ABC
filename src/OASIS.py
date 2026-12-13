import numpy as np
from sklearn.svm import SVC
from scipy.optimize import minimize
import time


class OASIS:
    def __init__(self, *, input_dim, F, low_in, high_in, low_out, high_out, seed=0):
        """
        Khởi tạo các tham số đầu vào bao gồm:
        input_dim: chiều đầu vào
        F: hàm từ R^(input_dim) -> R^(t)
        low_out, high_out: khoảng giá trị của tập đích
        low_in, high_in: khoảng giá trị của tập đầu vào
        seed: hạt giống cho bộ sinh số ngẫu nhiên
        """
        self.s = input_dim
        self.F = F
        self.svm_classifier = SVC(kernel='rbf', C=10)
        self.X_train = []
        self.Y_train = []
        self.low_in = np.asarray(low_in, dtype=float)
        self.high_in = np.asarray(high_in, dtype=float)
        self.low_out = np.asarray(low_out, dtype=float)
        self.high_out = np.asarray(high_out, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.excution_time = None
        self.evaluation_time = None

    def phi(self, vector_x):
        """Trả về 1 nếu F(x) nằm trong [low_out, high_out], ngược lại -1."""
        y = np.asarray(self.F(vector_x))
        if np.all(self.low_out <= y) and np.all(y <= self.high_out):
            return 1
        return -1

    def value_of_manifold(self, list_of_vector_x):
        return self.svm_classifier.decision_function(np.asarray(list_of_vector_x).reshape(1, -1))[0]

    def active_learning(self, *, len_of_initial_sample, len_of_final_sample):
        """Fit model SVM sau đó thực thi active learning để tìm điểm nằm trên biên Psi_n(x) = 0."""
        start_time = time.time()
        n = len_of_initial_sample
        N = len_of_final_sample

        initial_sample = list(self.rng.uniform(low=self.low_in, high=self.high_in, size=(n, self.s)))
        label_initial = [self.phi(x) for x in initial_sample]
        self.X_train, self.Y_train = initial_sample, label_initial

        # Đảm bảo có đủ cả 2 nhãn (+1 và -1) trước khi fit SVC lần đầu
        while len(set(self.Y_train)) < 2:
            extra_x = self.rng.uniform(low=self.low_in, high=self.high_in, size=(self.s,))
            self.X_train.append(extra_x)
            self.Y_train.append(self.phi(extra_x))
            n += 1

        while n < N:
            self.svm_classifier.fit(self.X_train, self.Y_train)
            x0 = self.rng.uniform(low=self.low_in, high=self.high_in, size=(self.s,))

            objective_func = lambda x: np.linalg.norm(x - x0)
            constraints = {'type': 'eq', 'fun': self.value_of_manifold}

            opt_result = minimize(
                objective_func,
                x0,
                bounds=list(zip(self.low_in, self.high_in)),
                method='SLSQP',
                constraints=constraints
            )
            x_star = opt_result.x
            self.X_train.append(x_star)
            self.Y_train.append(self.phi(x_star))
            n += 1

        self.svm_classifier.fit(self.X_train, self.Y_train)
        self.excution_time = time.time() - start_time

    def predict(self, list_of_vector_x):
        """Dự đoán nhãn (+1 / -1) cho một điểm hoặc nhiều điểm."""
        return self.svm_classifier.predict(np.atleast_2d(list_of_vector_x))

    def evaluate(self, n_test=10000, seed=123):
        """Đo độ chính xác phân loại biên trên điểm ngẫu nhiên mới trong Omega."""
        start_time = time.time()
        rng = np.random.default_rng(seed)
        X_test = rng.uniform(self.low_in, self.high_in, size=(n_test, self.s))
        y_true = np.array([self.phi(x) for x in X_test])
        y_pred = self.predict(list_of_vector_x=X_test)
        self.evaluation_time = time.time() - start_time
        return np.mean(y_true == y_pred)
    def predict_proba(self, list_of_vector_x):
        """Dự đoán xác suất nhãn (+1 / -1) cho một điểm hoặc nhiều điểm."""
        decision_values = self.svm_classifier.decision_function(np.atleast_2d(list_of_vector_x))
        probabilities = 1 / (1 + np.exp(-decision_values))
        return probabilities