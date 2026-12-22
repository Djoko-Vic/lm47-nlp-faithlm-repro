# FaithLM Reproduction & Targeted Improvements

Đồ án môn NLP: **Research on Faithful Explanation Methods for Large Language Models**  
Dựa trên bài báo: Chuang et al., *FaithLM: Towards Faithful Explanations for Large Language Models* (EACL 2026, tr. 3802–3824, [PDF](https://aclanthology.org/2026.eacl-long.177.pdf)).

## Tài liệu dự án

- [AGENTS.md](AGENTS.md) — Ngữ cảnh dự án, cấu trúc repo, hợp đồng giao diện và quy tắc làm việc.
- [docs/HANDOFF_GIA_BAO.md](docs/HANDOFF_GIA_BAO.md) — Kế hoạch bàn giao ban đầu cho phần tái hiện (13/12 → 19/12).
- [docs/HANDOFF_HOANG.md](docs/HANDOFF_HOANG.md) — Tài liệu bàn giao kết quả tái hiện v3 từ Gia Bảo cho Hoàng (20/12).
- [docs/RESULTS_DRAFT_EN.md](docs/RESULTS_DRAFT_EN.md) — Bản nháp phần kết quả tái hiện tiếng Anh.
- [docs/COLAB_PILOT.md](docs/COLAB_PILOT.md) — Ghi chú chạy thực nghiệm trên Colab T4.
- [DECISIONS.md](DECISIONS.md) — Bảng chốt các điểm sai khác giữa bài báo và mã gốc (kèm lịch sử cập nhật parser v2/v3 & giao diện).
- [RUNLOG.md](RUNLOG.md) — Nhật ký bắt buộc cho mọi lần chạy thí nghiệm lớn.
- [reports/baseline_v3/](reports/baseline_v3/) — Bảng tổng hợp CSV, biểu đồ đường cong và bảng rà 100 gợi ý của phần tái hiện.

## Cài đặt nhanh

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
pip install -r requirements.txt
```

> **Lưu ý:** Nếu chỉ muốn chạy thử luồng mock và bộ kiểm thử (Cổng G1), chỉ cần Python >= 3.10 và `PyYAML` (không cần tải GPU/Hugging Face).

## Chạy thử bằng bản Mock (Cổng G1)

Chạy Thuật toán 1 ở chế độ `--mock` (dữ liệu từ `data/golden20.jsonl`, tái lập theo `seed`, ghi kết quả chuẩn JSONL):

```bash
PYTHONPATH=src python3 scripts/run_alg1.py --config configs/ecqa_pilot.yaml --mock
```

Tệp kết quả sẽ được xuất vào thư mục `results/raw/` (được loại trừ khỏi git qua `.gitignore`).

## Chạy bộ kiểm thử

Với `pytest`:
```bash
pytest -v
```

Hoặc dùng thư viện chuẩn `unittest` (không cần cài `pytest`):
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Cấu trúc thư mục

```text
.
├── AGENTS.md                 # Ngữ cảnh & quy tắc làm việc
├── DECISIONS.md              # Bảng quyết định các điểm lệch bài/mã
├── RUNLOG.md                 # Nhật ký thí nghiệm
├── docs/                     # Tài liệu bàn giao & hướng dẫn Colab (HANDOFF_GIA_BAO, HANDOFF_HOANG, RESULTS_DRAFT_EN, COLAB_PILOT)
├── notebooks/                # Notebook Colab so sánh v3
├── configs/                  # Cấu hình YAML dùng chung (default.yaml, ecqa_pilot.yaml, copa_pilot.yaml)
├── data/                     # Bộ 20 mẫu vàng thật (golden20.jsonl) và snapshot benchmark500.jsonl
├── reports/baseline_v3/      # Bảng CSV, biểu đồ và bảng rà 100 gợi ý của đường chuẩn tái hiện
├── src/faithlm/              # Mã nguồn chính (pipeline, mock, baselines, eval, improvements)
├── scripts/                  # Điểm vào CLI cho chạy thí nghiệm, lấy mẫu gợi ý và tổng hợp báo cáo
├── tests/                    # Kiểm thử giao diện, schema JSONL, nhãn COPA, stop_rule, target parser v3
├── results/                  # Kết quả raw JSONL & log Colab lớn (không commit)
└── reference/                # Bản clone tham khảo ynchuang/FaithLM (không commit)
```

## Quy ước quan trọng

1. **Hợp đồng giao diện (khóa sau M2):** `explain`, `fidelity`, `hint_postprocess`, `should_stop` và schema JSONL 19 trường trong `src/faithlm/io.py`.
2. **Bật/tắt cải tiến bằng cờ YAML:** `use_hint_filter` và `separate_hint_model` mặc định `false` cho đường chuẩn tái hiện, bật `true` cho nhánh cải tiến trên cùng dữ liệu và seed.
3. **Bảo mật khóa API:** chỉ đọc từ biến môi trường (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_TOKEN`), không truyền qua CLI và không commit.
4. **Không sao chép mã nguồn bên ngoài:** tự cài đặt sạch dựa trên bài báo và ghi rõ mọi khác biệt trong `DECISIONS.md`.
