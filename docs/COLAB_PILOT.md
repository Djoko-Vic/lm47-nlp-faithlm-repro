# Chạy LM47 trên Colab T4

1. Mở `LM47_Colab_T4.ipynb` trên Colab, chọn runtime **T4 GPU** và chạy từ đầu. Khi notebook hỏi, tải `LM47_Colab_source.zip` lên.
2. Giữ `STAGE = "pilot"` cho lần đầu. Notebook chạy 2 ECQA train và 2 Balanced COPA test từ bản dữ liệu đã đóng gói, kiểm tra JSONL và in đáp án trước/sau cùng giải thích và gợi ý. Đọc các ví dụ để xác minh gợi ý phản bác lý do trong lời giải thích.
3. Chạy cell tải ZIP kết quả, kể cả khi lượt chạy lỗi và runtime còn mở. Gói có JSONL, prompt, cấu hình, nguồn dữ liệu, danh sách phiên bản thư viện, console log, thời gian và VRAM quan sát được.
4. Khi pilot ổn, chạy lại cell thí nghiệm với `STAGE = "golden20"` để đo 10 ECQA + 10 COPA, giữ cả ba ca Hình 18. Sau đó `STAGE = "pilot50"` chạy 50 ECQA theo handoff. Mỗi lượt dùng thư mục kết quả riêng.

Dữ liệu benchmark trong gói được chuẩn hóa từ cache Kali và có manifest SHA-256. `golden20` dành cho định tính và đo thời gian. Pilot và thí nghiệm so sánh lấy lát cắt từ `data/benchmark500.jsonl` để giữ cùng dữ liệu giữa các phương pháp. Thời gian trong notebook tính cả lần nạp mô hình. VRAM là mức sử dụng toàn GPU lấy mẫu mỗi 500 ms.

## Chuẩn bị so sánh sau pilot

Sau khi chốt cỡ mẫu, tạo YAML cho từng bộ dữ liệu với cùng lát cắt cho ba phương pháp. Các ví dụ sau dùng seed 42 và cấu hình pilot ECQA. Dùng cùng cấu hình với từng phương pháp rồi lặp lại ở seed 43 và 44.

```bash
PYTHONPATH=src python scripts/run_alg1.py --config configs/ecqa_pilot.yaml --samples data/benchmark500.jsonl --seed 42 --output results/compare/ecqa_alg1_42.jsonl
PYTHONPATH=src python scripts/run_baselines.py --method selfexp --config configs/ecqa_pilot.yaml --samples data/benchmark500.jsonl --seed 42 --output results/compare/ecqa_selfexp_42.jsonl
PYTHONPATH=src python scripts/run_baselines.py --method selfconsistency --config configs/ecqa_pilot.yaml --samples data/benchmark500.jsonl --seed 42 --output results/compare/ecqa_selfconsistency_42.jsonl
PYTHONPATH=src python scripts/make_report.py --input-dir results/compare --output-dir results/summary --plot
```

`--plot` cần matplotlib. Bỏ cờ để chỉ xuất CSV. Bảng so sánh dùng tỷ lệ mẫu từng flip trong số mẫu có ít nhất một cặp hợp lệ. Bảng theo bước dùng flip tích lũy và giữ điểm sau khi dừng. Bảng theo lần chạy ghi thêm tỷ lệ từng cặp, lượt lỗi trước và lượt lỗi sau.

Khi đã có log FaithLM đủ lớn của hai bộ, tạo bảng chấm 100 gợi ý bằng lệnh dưới đây. Công cụ chọn 50 câu mỗi bộ từ run seed 42, mỗi câu lấy ngẫu nhiên một gợi ý đã sinh. Bảng để trống nhãn để người chấm đánh giá quan hệ giữa lời giải thích và gợi ý.

```bash
PYTHONPATH=src python scripts/sample_hints.py --input-dir results/compare --output results/summary/hint_audit.csv
```
