# Mã nguồn và kết quả V7 – Nhóm 8 (SNA)

## Thay đổi so với v5
- `src/decoupling.py`: cạnh nội xét trong **cùng một lớp** (`internal_union`); cạnh cầu = cạnh OR không là cạnh nội ở lớp nào chứa nó; tham số `loops` bật/tắt khuyên độc lập với β (mặc định bật khi β > 0).
- `src/exp_group.py`: `bridge_fraction` dùng cùng định nghĩa. Chế độ `all` cũ không dùng cho E6–E9 nữa.
- `src/exp_v7.py`: E6 (thêm bốn cấu hình β × khuyên), E7 (p_out đến 0,03, Wilcoxon + Holm), E8 (10 mẫu nhiễu × 5 hạt giống, mọi lớp), E9 (đo 10 lần, trung vị, IQR).
- `src/kiem_thu_decoupling.py`: kiểm thử cặp 2–21, β = 0 ≡ CE-OR, tổng trọng số khi β = 1.

## Chạy lại (từ thư mục gốc)
```
PYTHONHASHSEED=0 python src/run.py               # E1–E5 -> results/results.json (~1 phút)
PYTHONHASHSEED=0 python src/exp_v7.py all        # E6–E9 -> results/v7_e*.json (~12 phút)
python src/kiem_thu_decoupling.py                # kiểm thử
```
Môi trường đã dùng: Python 3.13, NetworkX 3.7, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, Linux x86_64.
Baseline multinet (gói uunet) không chạy lại được trong môi trường này.
