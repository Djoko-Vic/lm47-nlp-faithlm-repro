# DECISIONS.md

Bảng chốt các điểm sai khác giữa bài báo *FaithLM* (EACL 2026) và mã nguồn gốc `ynchuang/FaithLM`, cùng mọi quyết định thiết kế của nhóm.

**Quy tắc:**
- Chốt toàn bộ bảng trước khi chạy thí nghiệm thật ở mốc M3/M4.
- Nếu cần thay đổi quyết định hoặc chữ ký giao diện sau mốc M2 (Cổng G1), cập nhật ngay tại đây và thông báo thành viên còn lại.

## 1. Các điểm bài báo và mã gốc không khớp

| ID | Điểm cần chốt | Bài báo (EACL 2026) | Mã gốc (`ynchuang/FaithLM`, đã xác minh) | Đề xuất mặc định | Quyết định của nhóm | Lý do | Ngày | Người quyết định |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D01 | Mẫu mỗi vòng tối ưu prompt (Alg. 2) | `30` (§4.2, Phụ lục C, Bảng 2), nhưng `15` ở §4.3 | `main_global.py:96`: `--ques_sample` mặc định `15` | `30` (theo Bảng 2) | *(chưa chốt)* | | | |
| D02 | Số bước tối ưu prompt (Alg. 2) | `20` (§3.3), `50` (§4.3), `50/100/100` cho ECQA/TriviaQA/COPA (Bảng 2) | `main_global.py:94–95`: `xai_iter=3`, `round_xai_iter=10` (30 bước chia 10 vòng) | Theo Bảng 2 (hoặc bản rút gọn nếu chạy ở M7) | *(chưa chốt)* | | | |
| D03 | Số bước tinh chỉnh giải thích (Alg. 1) | `20` | `main_local.py:139`: `--xai_iter` mặc định `20` | `20` | *(chưa chốt)* | | | |
| D04 | Điều kiện dừng sớm (Alg. 1) | Dừng ngay khi đáp án đảo (Thuật toán 1) | `main_local.py:350`: chỉ kiểm tra ở `iter % 5 == 0`, dừng nếu `sum(scores_list) != 0` | Cài cả `paper`, `code`, `none`; kết quả chính dùng `paper` | *(chưa chốt)* | | | |
| D05 | Định nghĩa điểm fidelity $S_E$ | Độ lệch xác suất/logit trên token liên quan (§3.1) vs. "flipping answer rates" (Hình 13) | `model/predictor.py:371,469`: `abs(acc_no_hint - acc_with_hint)` so với `gt`; không tính xác suất; parser rò rỉ `gt` | Cài sạch cả hai `score_mode`: `flip` (`pred != new_answer`, không rò rỉ `gt`) và `prob_diff`; ghi rõ chế độ dùng cho từng bảng/hình | *(chưa chốt)* | | | |
| D06 | Nhiệt độ & `do_sample` của mô hình đích $f$ | `0.7 / 0.5 / 0.7` cho ECQA / TriviaQA-Long / COPA (Bảng 2) | `model/predictor.py`: ECQA `0.7` (sinh đáp án) & `0.01` (chấm), TriviaQA `0.0`, **thiếu `do_sample=True`** (thực tế là greedy) | Theo Bảng 2 khi bật `do_sample=True`, hoặc greedy (`0.0`) để giảm nhiễu | *(chưa chốt)* | | | |
| D07 | Nhiệt độ & top-p của mô hình giải thích $g_E$ | `temperature=0.9`, `top_p=0.9` (Bảng 2) | `main_local.py:138`: `type=int, default=0.01`; `explainer.py`: GPT-3.5 cứng `0.9` (không `top_p`), Claude không truyền | `temperature=0.9`, `top_p=0.9` kiểu `float` | *(chưa chốt)* | | | |
| D08 | Bộ dữ liệu & sửa lỗi nhãn COPA / XCOPA | ECQA 500, TriviaQA-Long 300, Balanced COPA 500 | `main_local.py:106,126` & `main_global.py:81`: gán đè `answer` theo mẫu cuối; `main_global.py:168`: COPA gọi nhầm `preprocess_ecqa()`; ECQA đọc cả tập `train` | Sửa `answer[i] = option[i][label[i]]`; cắt 500 / 300 / 500; pilot 50 mẫu trước | *(chưa chốt)* | | | |
| D09 | Đường cong độ trung thực theo bước (Hình 3) | Trung bình ở bước 5, 10, 15, 20 | Dừng sớm nên các mẫu đảo sớm không có bản ghi ở bước sau | Carry-forward điểm tốt nhất/cuối sau khi dừng (hoặc chạy `stop_rule=none` cho biểu đồ) | *(chưa chốt)* | | | |
| D10 | Số lần chạy & seed | Trung bình 3 lần (§4.2) | Không có seed cố định | 3 seed cố định (vd. `42, 43, 44`), báo cáo trung bình ± độ lệch chuẩn | *(chưa chốt)* | | | |
| D11 | Mô hình đích & mô hình giải thích thay thế | Đích: Vicuna-7B, Phi-2; Giải thích: GPT-3.5-Turbo, Claude-2 | `lmsys/vicuna-7b-v1.5`, `microsoft/phi-2`; API cũ Azure `gpt35turbo` & `claude-2` (đã ngừng) | Đích giữ Vicuna-7B / Phi-2 (4-bit nếu cần); explainer mở chạy cục bộ/T4 | Explainer: `Qwen/Qwen3-8B` (4-bit, `enable_thinking=False`, dự phòng `Qwen/Qwen3-4B`); Target: Vicuna-7B 4-bit hoặc Phi-2 (Bảo xác nhận ở M1) | Không tốn phí API, thuần text, vừa VRAM T4 16 GB, suy luận & phủ định mạnh hơn đời 2.5 | 13/12/2026 | Nhóm |
| D12 | Prompt giải thích & gợi ý | Bảng 8 (không thẻ `<EXP>`) vs. Hình 14 (có thẻ `<EXP>`) | `main_local.py` dùng prompt giống Hình 14; `predictor.py` dùng `### Hint:` cho ECQA/COPA và `### Goal:` cho TriviaQA | Chuẩn hóa 1 bộ prompt thống nhất, lưu nguyên văn trong repo và log kèm mỗi lần chạy | *(chưa chốt)* | | | |
| D13 | Prompt đánh giá Truthfulness (Bảng 9) | Bảng 9 ghi trùng `(G-2) irrelevant contents` và `(G-3) irrelevant contents` | Không có mã đánh giá trong repo gốc | Sửa G-2 thành `dissimilar / opposite contents`, G-3 thành `non-relevant / irrelevant contents` | *(chưa chốt)* | | | |

## 2. Lịch sử thay đổi hợp đồng giao diện (sau M2)

*(Chưa có thay đổi nào. Mọi thay đổi chữ ký hàm hoặc schema JSONL sau Cổng G1 phải ghi tại đây.)*
