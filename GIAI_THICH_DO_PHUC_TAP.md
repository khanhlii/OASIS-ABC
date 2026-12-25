# Giải thích chi tiết cách tính Độ phức tạp Thuật toán (`OASIS + ABC` vs `Pure_ABCRejection`)

Tài liệu này giải thích từng bước lý do xuất hiện các công thức Big-$O$ trong báo cáo [Report/bao_cao/latex.tex](Report/bao_cao/latex.tex), đối chiếu trực tiếp với mã nguồn tại [src/OASIS.py](src/OASIS.py), [src/ABC.py](src/ABC.py), [src/PURE_ABC.py](src/PURE_ABC.py) và [src/metrics.py](src/metrics.py).

---

## 1. Bảng quy ước ký hiệu

- $d = s$: số chiều của không gian tham số đầu vào $\Omega \subset \mathbb{R}^d$ (trong bài toán HMM là $d = 1$; trong 2D/Lotka–Volterra là $d = 2$).
- $C_{\text{sim}}$: chi phí thời gian cho **1 lần gọi** hàm mô phỏng và tính khoảng cách `rho(theta)` (gồm `stimulate(theta)` tạo chuỗi dài $L$ và `summary_statistics`).
- $N_{\text{init}}$: số điểm lấy mẫu ngẫu nhiên ban đầu trước khi vào vòng lặp học chủ động.
- $N_{\mathrm{tr}}$: tổng số điểm dùng để huấn luyện OASIS ($N_{\mathrm{tr}} = N_{\text{init}} + N_{\text{extra}}$).
- $N_{\mathrm{sv}}$: số vectơ hỗ trợ (*support vectors*) mà RBF-SVM giữ lại sau khi huấn luyện ($N_{\mathrm{sv}} \le N_{\mathrm{tr}}$).
- $K_{\text{sqp}}$: số bước lặp của thuật toán tối ưu `SLSQP` cho mỗi truy vấn biên $\psi_n(x) = 0$.
- $M$: tổng số ứng viên rút từ phân phối tiên nghiệm trong pha suy luận (*Inference*).
- $B$: kích thước một lô (*batch*) xử lý đồng thời (với `run_fixed` thì $B = M$; với `run_adaptive` thì $B = \text{batch\_size}$).
- $M_{\text{acc}}$: tổng số mẫu hậu nghiệm được chấp nhận cuối cùng ($M_{\text{acc}} \le M$).
- $\alpha \in [0, 1]$: tỷ lệ ứng viên vượt qua bộ lọc mềm $A_\tau = \{\theta : \hat{p}(\theta) \ge \tau\}$ (trên HMM $L=200, \varepsilon=4$, $\alpha \approx 0.592$).
- $c_{\text{svm}}$: hằng số thời gian cho một phép tính hạt nhân trên một chiều dữ liệu ở bước `predict_proba`.

---

## 2. Tại sao `Pure_ABCRejection` có độ phức tạp như trong bảng?

### 2.1. Pha Huấn luyện (Train): $O(1)$
- `Pure_ABCRejection` không dựng mô hình học máy thay thế nào trước khi suy luận. Hàm `__init__` chỉ mã hóa chuỗi quan sát và tính `s_obs` một lần duy nhất, độc lập với $M$ $\Rightarrow$ **$O(1)$**.

### 2.2. Pha Suy luận (`run_fixed`): $O(M \cdot C_{\text{sim}})$
Trong `Pure_ABCRejection.run_fixed(n_samples=M)`:
1. Sinh một mảng $M$ ứng viên $\in \mathbb{R}^{M \times d}$ tốn $O(M d)$.
2. Chạy vòng lặp `for theta in candidates`: với **mọi** ứng viên (không bỏ qua điểm nào), gọi `self.rho(theta)` tốn $C_{\text{sim}}$ cho mỗi điểm $\Rightarrow M \cdot C_{\text{sim}}$.
3. Vì $C_{\text{sim}} \gg d$, tổng thời gian bị chi phối bởi $O(M \cdot C_{\text{sim}})$.

### 2.3. Số lần gọi oracle `stimulate()`: $M$
- Không có bộ lọc nên tất cả $M$ ứng viên đều phải gọi `stimulate()` đúng 1 lần $\Rightarrow M$.

### 2.4. Bộ nhớ đỉnh (Space): $O(B d + M_{\text{acc}} d)$
- Ở mỗi batch kích thước $B$, mảng ứng viên `candidates` chiếm $O(B d)$ (khi chạy `run_fixed` một lượt $B = M$ thì là $O(M d)$).
- Danh sách `accepted` tích lũy qua các batch chỉ lưu các điểm được chấp nhận $\Rightarrow O(M_{\text{acc}} d)$.

---

## 3. Tại sao pha Huấn luyện `OASIS` có độ phức tạp $O(N_{\mathrm{tr}}^3 d \text{--} N_{\mathrm{tr}}^4 d + N_{\mathrm{tr}} C_{\text{sim}} + N_{\mathrm{tr}} K_{\text{sqp}} N_{\mathrm{sv}} d)$?

Hãy nhìn trực tiếp vào từng bước trong `OASIS.active_learning` ([src/OASIS.py](src/OASIS.py)):

### 3.1. Hạng mục $N_{\mathrm{tr}} C_{\text{sim}}$ (Chi phí gọi hàm mục tiêu / oracle)
- Trước vòng lặp: gán nhãn `phi(x)` cho $N_{\text{init}}$ điểm ngẫu nhiên $\Rightarrow N_{\text{init}}$ lần gọi `F` (`rho`).
- Trong vòng lặp `while n < N_tr`: mỗi lần thêm 1 điểm $x^*$ (hoặc một batch nhỏ) và gọi `phi(x*)` đúng 1 lần.
- Tổng số lần gọi hàm `rho` trong cả pha train đúng bằng `n_evals` $= N_{\mathrm{tr}}$ $\Rightarrow$ chi phí mô phỏng là **$O(N_{\mathrm{tr}} C_{\text{sim}})$**.

### 3.2. Hạng mục $N_{\mathrm{tr}}^3 d \text{--} N_{\mathrm{tr}}^4 d$ (Chi phí huấn luyện lại `SVC.fit` ở mỗi vòng)
- Để huấn luyện một máy RBF-SVM chuẩn (`libsvm` trong `SVC.fit`) trên tập dữ liệu hiện có kích thước $n$:
  - Trước tiên cần tính ma trận nhân Gram $K \in \mathbb{R}^{n \times n}$ gồm $n^2$ cặp, mỗi cặp tính bình phương khoảng cách Euclid $d$-chiều tốn $O(d)$ $\Rightarrow O(n^2 d)$.
  - Tiếp theo bộ giải SMO giải bài toán quy hoạch toàn phương (QP) trên $n$ biến đối ngẫu $\beta_1, \dots, \beta_n$: trong thực hành tốn từ **$O(n^2 d)$** (khi dữ liệu tách biệt tốt, $N_{\mathrm{sv}}$ ít) đến **$O(n^3 d)$** (trường hợp xấu nhất khi biên nhiễu, nhiều vectơ hỗ trợ sát ngưỡng `C`).
- Vì `OASIS.active_learning` (với `batch_size=1`) **fit lại SVM ở mỗi bước $n = N_{\text{init}}, \dots, N_{\mathrm{tr}}-1$**, tổng chi phí cộng dồn là:
  $$\sum_{n=N_{\text{init}}}^{N_{\mathrm{tr}}} O(n^2 d \text{--} n^3 d) \approx O(N_{\mathrm{tr}}^3 d \text{--} N_{\mathrm{tr}}^4 d)$$
  *(Nhờ công thức tổng lũy thừa: $\sum_{n=1}^{N} n^2 \sim N^3/3$ và $\sum_{n=1}^{N} n^3 \sim N^4/4$.)*
- Sau khi thoát vòng lặp, Platt scaling (`CalibratedClassifierCV(..., cv=5)`) chạy thêm 5 lần `SVC.fit` trên $\frac{4}{5} N_{\mathrm{tr}}$ mẫu $\Rightarrow$ tốn $O(N_{\mathrm{tr}}^3 d)$, nhỏ hơn hoặc bằng tổng vòng lặp nên **không làm tăng bậc tiệm cận**.

### 3.3. Hạng mục $N_{\mathrm{tr}} K_{\text{sqp}} N_{\mathrm{sv}} d$ (Chi phí giải `SLSQP` tìm điểm biên)
- Tại mỗi bước trong $O(N_{\mathrm{tr}})$ vòng lặp, hàm `minimize(..., method='SLSQP')` chạy trung bình $K_{\text{sqp}}$ bước lặp tối ưu để chiếu $x_0$ lên $\psi_n(x) = 0$.
- Trong mỗi lần `SLSQP` gọi ràng buộc `fun(x)` hoặc gradient `jac(x)` (hàm `_build_rbf_constraint`), nó phải tính khoảng cách từ $x \in \mathbb{R}^d$ đến toàn bộ $N_{\mathrm{sv}}$ vectơ hỗ trợ $\Rightarrow$ tốn **$O(N_{\mathrm{sv}} d)$** mỗi lần gọi.
- Nhân qua $K_{\text{sqp}}$ bước và $O(N_{\mathrm{tr}})$ vòng lặp $\Rightarrow$ **$O(N_{\mathrm{tr}} K_{\text{sqp}} N_{\mathrm{sv}} d)$**.

### 3.4. Tại sao đo Empirical Big-$O$ pha Train lại ra $\beta_{\text{train}} = 1.355$ thay vì $3$ hay $4$?
- Lý thuyết $O(N_{\mathrm{tr}}^3 d \text{--} N_{\mathrm{tr}}^4 d)$ đúng trong **giới hạn tiệm cận $N_{\mathrm{tr}}$ rất lớn** (hàng nghìn đến chục nghìn điểm) khi `SVC.fit` thống trị thời gian chạy.
- Ở bài toán HMM 1D của dự án, miền đo là $N_{\mathrm{tr}} \in [60, 260]$ và số vectơ hỗ trợ thực tế rất nhỏ ($N_{\mathrm{sv}} \approx 25$). Kết quả `cProfile` chỉ ra `SVC.fit` chạy bằng C (`libsvm`) tốn **chưa đến $2\%$**, còn **`SLSQP` (Python/SciPy wrapper + đánh giá ràng buộc) chiếm tới $\approx 96\%$** thời gian! Vì $N_{\mathrm{sv}}$ nhỏ và gần như bão hòa sớm, mỗi vòng lặp active learning tốn thời gian gần như hằng số ($\sim 30\text{--}45\text{ ms}$), nên tổng thời gian từ $N_{\mathrm{tr}}=60$ đến $260$ tăng gần tuyến tính/siêu tuyến tính nhẹ với $\beta = 1.355$.

---

## 4. Tại sao pha Suy luận `OASIS + ABC` (`run_fixed`) có độ phức tạp $O(M N_{\mathrm{sv}} d + \alpha M C_{\text{sim}})$?

Trong `ABC.run_fixed(n_samples=M)`:
1. **Bước lọc mềm (`model.predict_proba(candidates)`):**
   - Để dự đoán xác suất cho $M$ ứng viên, RBF-SVM cần tính hàm quyết định $\psi_N(\theta) = b + \sum_{i=1}^{N_{\mathrm{sv}}} \beta_i y_i \exp(-\gamma \|x_i - \theta\|_2^2)$ cho từng ứng viên trong $M$ ứng viên $\Rightarrow$ mất **$O(M N_{\mathrm{sv}} d)$** phép tính. (Áp dụng thêm hàm sigmoid Platt $1/(1+e^{A\psi + B})$ cho $M$ số chỉ tốn $O(M)$ không đáng kể.)
2. **Bước kiểm định lại (`rho(theta)` trên tập $A_\tau$):**
   - Chỉ tỷ lệ $\alpha \in [0, 1]$ ứng viên có $\hat{p}(\theta) \ge \tau$ vượt qua bộ lọc mềm, tức còn $\alpha M$ điểm đi vào vòng lặp gọi `self.rho(theta)` $\Rightarrow$ tốn **$O(\alpha M C_{\text{sim}})$**.
3. Cộng hai pha lại ta được: **$O(M N_{\mathrm{sv}} d + \alpha M C_{\text{sim}})$**.
   - Nếu `predict_proba` trên 1 điểm rẻ hơn rất nhiều so với mô phỏng ($N_{\mathrm{sv}} d \ll C_{\text{sim}}$) và bộ lọc loại được nhiều vùng vô vọng ($\alpha$ nhỏ), hằng số đứng trước $M$ giảm mạnh so với $C_{\text{sim}}$ của Pure ABC.
   - Đồng thời bậc theo $M$ vẫn là tuyến tính **$O(M^1)$** — khớp sát với kết quả khớp `curve_fit`: $\beta_{\text{pure}} = 1.017$ và $\beta_{\text{oasis}} = 0.987$.

---

## 5. Tại sao Bộ nhớ đỉnh (Space) của `OASIS + ABC` là $O(N_{\mathrm{tr}}^2 + B N_{\mathrm{sv}} + M_{\text{acc}} d)$?

- **$O(N_{\mathrm{tr}}^2)$:** Khi `SVC.fit` huấn luyện trên $N_{\mathrm{tr}}$ mẫu (và khi `CalibratedClassifierCV` hiệu chỉnh), `libsvm`/NumPy cấp phát bộ nhớ lưu các phần tử ma trận kernel và tập huấn luyện. (Trong thí nghiệm $N_{\mathrm{tr}} = 110$, `tracemalloc` đo được đỉnh pha Train chỉ $99.8\text{ KB}$.)
- **$O(B N_{\mathrm{sv}})$:** Khi gọi `predict_proba` cho một lô $B$ ứng viên (`B = 50,000` ở bài đo `tracemalloc`), thư viện tính ma trận nhân kích thước $B \times N_{\mathrm{sv}}$ cùng các mảng trung gian `probs`, `filtered` $\Rightarrow$ giải thích vì sao `OASIS Inf` tốn $3{,}127.9\text{ KB}$, cao hơn `Pure` ($888.6\text{ KB}$ vốn chỉ chứa mảng `candidates` $B \times d$ kích thước $50{,}000 \times 1$). Nếu giảm `batch_size` (ví dụ `B = 3,000`), bộ nhớ đỉnh pha Inference giảm tương ứng gần 16 lần.
- **$O(M_{\text{acc}} d)$:** Bộ nhớ lưu tập mẫu hậu nghiệm cuối cùng.

---

## 6. Giải thích Điểm hòa vốn $M^*$ và Độ phức tạp của `run_adaptive` (Split-half $W_1$)

### 6.1. Công thức điểm hòa vốn $M^*$
Tổng thời gian toàn bộ của `OASIS + ABC` gồm thời gian train cố định $T_{\text{train}}$ cộng thời gian inference tuyến tính theo $M$:
$$T_{\text{OASIS, total}}(M) = T_{\text{train}} + M \cdot \big(c_{\text{svm}} N_{\mathrm{sv}} d + \alpha C_{\text{sim}}\big)$$
Trong khi `Pure_ABCRejection` tốn $T_{\text{Pure}}(M) = M \cdot C_{\text{sim}}$. Cho $T_{\text{OASIS, total}}(M) \le T_{\text{Pure}}(M)$:
$$T_{\text{train}} \le M \cdot \Big((1 - \alpha) C_{\text{sim}} - c_{\text{svm}} N_{\mathrm{sv}} d\Big) \implies M^* = \frac{T_{\text{train}}}{(1 - \alpha) C_{\text{sim}} - c_{\text{svm}} N_{\mathrm{sv}} d}$$
- Khi $M > M^*$, phần thời gian tiết kiệm được ở pha Inference vượt qua chi phí train ban đầu $T_{\text{train}}$.
- Trên HMM $L=200, \varepsilon=4$, với $T_{\text{train}} \approx 1.804\text{ s}$ và độ tiết kiệm đo được $\approx (4.491 - 2.972)/150{,}000 = 1.013 \times 10^{-5}\text{ s/ứng viên}$, ta thu được $M^* \approx 178{,}158$ ứng viên.

### 6.2. Tại sao kiểm tra Split-half $W_1$ theo `check_growth` giảm từ $O(\frac{M^2}{B} \log M)$ xuống $O(M \log M)$?
- Để tính `wasserstein_distance` giữa 2 nửa mẫu kích thước $n_t / 2$ (ở 1D), thuật toán phải **sắp xếp (sort)** mảng đó $\Rightarrow$ tốn $O(n_t \log n_t)$.
- **Nếu kiểm tra sau mọi batch cố định $B$:** Có $T = M/B$ batch, batch thứ $t$ có $n_t \propto t B$ mẫu $\Rightarrow$ tổng chi phí là:
  $$\sum_{t=1}^{M/B} O\big(t B \log(t B)\big) = O\!\left(\frac{M^2}{B} \log M\right) \quad \text{(tăng bậc bình phương theo } M\text{!)}$$
- **Với `check_growth = r` (trong code là $r = 0.15$):** Ta chỉ chạy sort lại khi số mẫu chấp nhận tăng tối thiểu $(1+r)$ lần so với lần kiểm tra trước. Số lần kiểm tra lúc này tạo thành cấp số nhân: $n_0, n_0(1+r), n_0(1+r)^2, \dots, M_{\text{acc}}$, tức chỉ có $K_{\text{chk}} = O(\log_{1+r} M)$ lần kiểm tra! Tổng chi phí là tổng cấp số nhân:
  $$\sum_{k=0}^{K_{\text{chk}}} O\big(n_0 (1+r)^k \log(n_0 (1+r)^k)\big) = O(M_{\text{acc}} \log M_{\text{acc}}) \le O(M \log M)$$
  Vì vậy trong thực nghiệm $M=150{,}000$, tổng thời gian kiểm tra `eval_overhead_time` chỉ tốn vỏn vẹn **$5\text{--}8\text{ ms}$**!
