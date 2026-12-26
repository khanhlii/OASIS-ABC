# Nguồn gốc dữ liệu và mô hình đầu vào

Kho mã nguồn này **không sử dụng tập dữ liệu tĩnh tải từ bên ngoài**; toàn bộ dữ liệu thí nghiệm đều là **dữ liệu tổng hợp (synthetic data)** được sinh xác định từ hạt giống ngẫu nhiên đọc trong `config.yaml`, giúp loại bỏ hoàn toàn việc truy cập mạng khi chạy (`scripts/run_all.py`).

## 1. Các bài toán kiểm chứng

1. **Bài toán Set Inversion 2D (`P_circle`, `P_ring`, `P_doughnut`)**
   - **Nguồn gốc công thức:** Bộ bài toán chuẩn hình học nghịch trong bài báo gốc OASIS (*Outer Approximation via Active Learning and Support Vector Machines*, Section 4 / Numerical Examples, tệp tham khảo `reference/2105.15024v1.pdf`).
   - **Đáp số đối chứng (Ground truth):** Miền giải tích chính xác của bất đẳng thức $l_{\mathrm{out}} \le F(x, y) \le u_{\mathrm{out}}$ đánh giá trực tiếp trên lưới tọa độ đều 2D.

2. **Hệ phương trình vi phân Lotka–Volterra (ODE 2 tham số)**
   - **Nguồn gốc mô hình:** Ví dụ hệ động lực học con mồi – vật ăn thịt trong bài báo OASIS (*Section 4.3*), tìm tập tham số $(p_2, p_4) \in [0.01, 0.1]^2$ sao cho quần thể con mồi duy trì $\min_{t \in [0, 20]} u(t) \ge 10$.
   - **Đáp số đối chứng:** Tích phân số bằng lược đồ Runge–Kutta bậc 4 (`RK4`, $n_{\mathrm{steps}} = 1000$) trên toàn bộ lưới đều $101 \times 101$.

3. **Mô hình Markov Ẩn nhị phân 2 trạng thái đối xứng (HMM)**
   - **Nguồn gốc mô hình:** Bài toán suy diễn Bayes xấp xỉ (ABC) chuẩn trên chuỗi nhị phân độ dài $L \in \{20, 200\}$, tham số xác suất chuyển trạng thái $\theta \in [0, 1]$, nhiễu quan sát $\gamma = 0.8$, thống kê tóm tắt số lần đổi ký tự $S(x)$. Tham khảo từ tài liệu môn học và hướng dẫn ABC (`reference/Approximate Bayesian Computation.pdf`).
   - **Đáp số đối chứng:**
     - **True Posterior chính xác:** Tính bằng thuật toán Forward log-scale trên lưới $2000$ điểm tham số $\theta \in (0, 1)$.
     - **Target ABC Limit:** Xấp xỉ phân phối giới hạn của ABC Rejection chuẩn tại ngưỡng $\varepsilon$ bằng $1{,}000{,}000$ mẫu mô phỏng độc lập (`reference_seed: 999`).

## 2. Giấy phép sử dụng
- Toàn bộ mã nguồn sinh dữ liệu và kịch bản thực nghiệm do nhóm phát triển phục vụ đồ án học phần *Phương pháp số cho Khoa học Dữ liệu* (`24TTH_TN`, Trường ĐH Khoa học Tự nhiên – ĐHQG TP.HCM), sử dụng cho mục đích học tập và nghiên cứu học thuật.
- Các bài báo tham khảo được trích dẫn đầy đủ nguồn tác giả gốc trong báo cáo.
