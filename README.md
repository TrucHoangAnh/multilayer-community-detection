# Phát hiện cộng đồng trên mạng xã hội đa lớp

Mã nguồn, dữ liệu và kết quả thực nghiệm cho đề tài môn **Phân tích Mạng Xã hội (SNA)**, cao học Công nghệ thông tin.

Thuật toán cơ sở: A. Santra et al., "Efficient community detection in multilayer networks using Boolean compositions," *Front. Big Data*, vol. 6, 1144793, 2023. Phương pháp **WL-Merge** (gộp các lớp có trọng số) là đề xuất của nhóm, không phải của bài báo trên.

## Nội dung kho

| Thư mục / tệp | Nội dung |
|---|---|
| `src/run.py` | Cài đặt các phương pháp và chạy thí nghiệm E1–E5 |
| `src/make_figures.py` | Vẽ các hình của Mục 5 từ `results/results.json` |
| `data/AUCS/` | Bộ AUCS: 61 nút, 5 lớp, 620 cạnh (nguồn: github.com/CoMuNeLab/CS-Aarhus) |
| `data/Lazega/` | Bộ Lazega: 71 nút, 3 lớp (nguồn: github.com/CoMuNeLab/Lazega-Law-Firm) |
| `results/results.json` | Kết quả thô của mọi thí nghiệm |
| `figs/` | Các hình đã vẽ |
| `tai-lieu/` | Bài báo cơ sở [2] (bản PDF, giấy phép CC BY) |
| `DATA_LICENSE.md` | Giấy phép và nguồn trích dẫn của dữ liệu |

## Nguồn gốc của mã

Mã trong `src/` được viết mới cho đề tài, không sao chép từ mã nguồn của bài báo [2]. Mỗi hàm có chú thích nêu rõ dựa trên nguồn nào:

| Thành phần | Nguồn |
|---|---|
| Louvain (thuật toán đơn lớp COMM) | Thư viện NetworkX |
| Omega index | Công thức của bài báo [2], tự cài đặt |
| C-SG-OR, C-SG-AND | Theo định nghĩa phép OR/AND giữa các lớp của [2] |
| Modularity đa lớp | Dạng của Mucha et al., *Science*, 2010; tự cài đặt Louvain tổng quát |
| WL-Merge | Đề xuất của đề tài, không có trong [2] |
| Mô hình nhiễu (E3), lấy mẫu lại cạnh (E4) | Thiết kế của đề tài |
| CE-OR của [2] | Chưa cài đặt |

## Các phương pháp được so sánh

Từng lớp riêng; C-SG-OR; C-SG-AND; modularity đa lớp (dạng Mucha et al., hệ số ghép lớp 1); gộp đều (λ = 1); WL-Merge với λ ∈ {0; 0,2; 0,5}. CE-OR của bài báo gốc **chưa được cài đặt**. Thuật toán đơn lớp dùng chung là Louvain (NetworkX).

## Các thí nghiệm

- E1: độ chính xác. Lazega so với nhãn văn phòng và lĩnh vực hành nghề (nhãn do nhóm chọn, không phải phân hoạch chuẩn); AUCS chưa có nhãn nên chỉ báo cáo modularity trung bình các lớp.
- E2: ảnh hưởng của λ.
- E3: chịu nhiễu khi thay một tỉ lệ cạnh của một lớp bằng cạnh ngẫu nhiên.
- E4: độ ổn định khi lấy mẫu lại 90% cạnh.
- E5: phân tích trọng số các lớp.

Mỗi cấu hình chạy 20 lần với hạt giống 0–19.

## Cách chạy lại

Cần Python 3.10 trở lên.

```bash
pip install -r requirements.txt
python src/run.py            # khoảng 1 phút, ghi results/results.json
python src/make_figures.py   # ghi các hình vào figs/
```

Kiểm tra: kết quả chạy lại trùng với `results/results.json` (trừ các giá trị thời gian chạy) với Python 3.13, NetworkX 3.7, scikit-learn 1.9.1, SciPy 1.18.1.

## Kết quả chính

- Khi dữ liệu sạch, WL-Merge không tốt hơn gộp đều, C-SG-OR và modularity đa lớp.
- Trọng số của lớp bị nhiễu giảm đúng như thiết kế. Trên Lazega, WL-Merge chịu nhiễu tốt hơn C-SG-OR nhưng không nhất quán hơn gộp đều.
- Các hạn chế: chỉ có hai bộ dữ liệu nhỏ; nhãn của Lazega là thuộc tính nút, không phải phân hoạch chuẩn; AUCS chưa có nhãn; chưa cài đặt CE-OR.

## Dữ liệu và giấy phép

Hai bộ dữ liệu là bản sao nguyên vẹn từ kho gốc, theo giấy phép ODbL 1.0 (xem `DATA_LICENSE.md`). Khi dùng lại, hãy trích dẫn theo hướng dẫn trong kho gốc.

## Tài liệu tham khảo

A. Santra, F. A. Irany, K. Madduri, S. Chakravarthy, and S. Bhowmick, "Efficient community detection in multilayer networks using Boolean compositions," *Front. Big Data*, vol. 6, Art. no. 1144793, 2023, doi: 10.3389/fdata.2023.1144793. Bản PDF trong `tai-lieu/` được đăng lại theo giấy phép Creative Commons Attribution (CC BY) của tạp chí.
