import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from scipy.optimize import minimize
import warnings

# Bỏ qua các cảnh báo tối ưu hóa để output gọn gàng hơn
warnings.filterwarnings('ignore')

class OASIS_SetInversion_SVM:
    def __init__(self, s, t, F, U_condition, omega_bounds):
        self.s = s  
        self.t = t  
        self.F = F  
        self.U_condition = U_condition  
        self.bounds = omega_bounds  
        self.svm_classifier = SVC(kernel='rbf', C=10) # Thêm C=10 để ranh giới rõ nét hơn
        self.X_train = []
        self.y_train = []

    def phi(self, x):
        if self.U_condition(self.F(x)):
            return 1
        return -1

    def manifold_equation(self, x):
        return self.svm_classifier.decision_function(x.reshape(1, -1))[0]

    def active_learning_loop(self, initial_X, total_samples):
        self.X_train = list(initial_X)
        self.y_train = [self.phi(x) for x in self.X_train]
        n = len(self.X_train)

        while n < total_samples:
            # Huấn luyện SVM nếu có đủ 2 loại nhãn (tránh lỗi)
            if len(set(self.y_train)) > 1:
                self.svm_classifier.fit(self.X_train, self.y_train)
            else:
                # Nếu mầm ban đầu xui xẻo chỉ có 1 nhãn, ta sinh điểm ngẫu nhiên tiếp
                x_rand = np.random.uniform([b[0] for b in self.bounds], [b[1] for b in self.bounds], self.s)
                self.X_train.append(x_rand)
                self.y_train.append(self.phi(x_rand))
                n += 1
                continue

            x0 = np.random.uniform([b[0] for b in self.bounds], [b[1] for b in self.bounds], self.s)
            objective_func = lambda x: np.linalg.norm(x - x0)
            constraints = {'type': 'eq', 'fun': self.manifold_equation}
            
            opt_result = minimize(
                objective_func, x0, bounds=self.bounds, 
                method='SLSQP', constraints=constraints
            )
            x_star = opt_result.x
            
            self.X_train.append(x_star)
            self.y_train.append(self.phi(x_star))
            n += 1

        self.svm_classifier.fit(self.X_train, self.y_train)
        return np.array(self.X_train), np.array(self.y_train), self.svm_classifier

# ==========================================
# 1. ĐỊNH NGHĨA BÀI TOÁN (VÍ DỤ TÌM HÌNH TRÒN)
# ==========================================
def F_circle(x):
    # F1(x, y) = x^2 + y^2
    return x[0]**2 + x[1]**2

def U_condition_circle(val):
    # P_circle = F1^(-1)([0, 2])
    return 0 <= val <= 2

# Không gian trạng thái Omega = [-3, 3] x [-3, 3]
omega_bounds = [(-3, 3), (-3, 3)]

# ==========================================
# 2. KHỞI TẠO VÀ CHẠY THUẬT TOÁN
# ==========================================
print("Khởi tạo thuật toán OASIS...")
oasis = OASIS_SetInversion_SVM(s=2, t=1, F=F_circle, U_condition=U_condition_circle, omega_bounds=omega_bounds)

# Tạo 20 điểm mầm khởi tạo ngẫu nhiên
np.random.seed(42)
initial_X = np.random.uniform(low=-3, high=3, size=(20, 2))

print("Đang tiến hành học chủ động (Active Learning) để tìm 150 mẫu tối ưu...")
X_final, y_final, svm_model = oasis.active_learning_loop(initial_X, total_samples=150)
print("Hoàn tất huấn luyện!")

# ==========================================
# 3. TRỰC QUAN HÓA KẾT QUẢ
# ==========================================
# Vẽ lưới nền (background grid) để xem mô hình phân loại không gian ra sao
xx, yy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
Z = svm_model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 8))
plt.contourf(xx, yy, Z, alpha=0.3, levels=[-1, 0, 1], colors=['blue', 'red'])

# Tách điểm dựa trên nhãn để vẽ
X_inside = X_final[y_final == 1]
X_outside = X_final[y_final == -1]

plt.scatter(X_inside[:, 0], X_inside[:, 1], c='red', label='Trong tập (Nhãn 1)', edgecolors='k')
plt.scatter(X_outside[:, 0], X_outside[:, 1], c='blue', label='Ngoài tập (Nhãn -1)', edgecolors='k')

# Vẽ ranh giới thực tế (Ground truth) để đối chiếu: vòng tròn bán kính sqrt(2)
circle_true = plt.Circle((0, 0), np.sqrt(2), color='green', fill=False, linestyle='--', linewidth=2, label='Ground Truth (x^2+y^2=2)')
plt.gca().add_patch(circle_true)

plt.xlim(-3, 3)
plt.ylim(-3, 3)
plt.title("OASIS Active Learning: Phục dựng tập hình tròn (Circle)")
plt.xlabel("Trục x")
plt.ylabel("Trục y")
plt.legend()
plt.grid(True)
plt.show()