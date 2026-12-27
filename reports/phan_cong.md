# Tuyên bố phân công công việc nhóm

- **Môn học:** Phương pháp số cho Khoa học Dữ liệu (`24TTH_TN`)
- **Đề tài:** `OASIS_ABC` — Tăng tốc suy diễn Bayes xấp xỉ (ABC) bằng bộ bao hình học thích nghi OASIS
- **Mã nhóm:** `Nhom_03`
- **Số thành viên:** 2

## Bảng phân công chi tiết

| Thành viên | MSSV | Tệp mã nguồn phụ trách chính | Nội dung thực nghiệm & phân tích | Mục báo cáo phụ trách | Trọng trách khi bảo vệ (20 phút + 15 phút Q&A) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Dương Đăng Khoa** | `24110185` | `src/OASIS.py`, `Notebook/OASIS.ipynb`, `data/README.md` | Thiết kế và nâng cấp bộ bao hình học **OASIS** (Active Learning với `SLSQP` + gradient giải tích, soft-margin `C`, hiệu chỉnh xác suất Platt scaling); kiểm chứng 3 bài toán Set Inversion 2D (`P_circle`, `P_ring`, `P_doughnut`) và hệ ODE Lotka–Volterra (RK4) | Mục 1 (Bài toán & đối chứng), Mục 2.1 (Cơ chế `OASIS` & kết quả 2D/ODE) | Mở đầu bài trình bày: đặt vấn đề Set Inversion & ABC, cơ chế học biên `OASIS`, lý do phải dùng Platt scaling + gradient giải tích và kết quả 2D/ODE |
| **Lê Thành Khánh** *(Nhóm trưởng)* | `24110028` | `src/ABC.py`, `src/PURE_ABC.py`, `src/metrics.py`, `Notebook/ABC_cai_tien.ipynb`, `scripts/run_all.py`, `config.yaml`, `tests/test_core.py` | Tích hợp luồng 2 pha `OASIS + ABC` (lọc mềm $\tau=0.05$ + kiểm định lại) và đối chứng `Pure_ABC`; hệ thống đo $W_1$/TVD/Split-half $W_1$; chạy đa seed $L=200$, thí nghiệm nghịch $L=20$, Big-$O$ + profiling, khoảng tin cậy 95%, unit test | Mục 2.2 (Tích hợp & so sánh `OASIS + ABC`), Mục 3, 4, 5, 6, 7, 8 | Trình bày tích hợp lọc mềm vào ABC, đối đầu $L=200$ vs $L=20$, tách 3 nguồn sai số, tự dừng Split-half $W_1$, Big-$O$ & bảng quyết định |

## Cam kết đóng góp
- Cả hai thành viên đều nắm cấu trúc toàn bộ kho mã nguồn, tái lập được mọi kết quả qua `python scripts/run_all.py --config config.yaml` và `pytest -q`, và sẵn sàng trả lời chéo 4 câu hỏi vấn đáp chung (Mục 6.8).
