# AGENTS.md (FAITHLM_CONTEXT)

Tệp ngữ cảnh cho agent khởi tạo và hỗ trợ dự án. Đặt ở gốc repo. Đọc hết tệp trước khi tạo hoặc chỉnh sửa mã nguồn.

## 1. Dự án

- **Tên đồ án:** Research on Faithful Explanation Methods for Large Language Models. Nhóm 2 người.
- **Bài gốc:** Chuang et al., *FaithLM: Towards Faithful Explanations for Large Language Models*, EACL 2026, tr. 3802–3824. PDF: https://aclanthology.org/2026.eacl-long.177.pdf
- **Hướng đi:** kết hợp (1) tái hiện phần lõi của bài, rồi (2) cải thiện có mục tiêu ở các điểm yếu đã tìm thấy.
- **Phân công:**
  - **Gia Bảo:** tái hiện (pipeline, baseline, chạy thí nghiệm gốc). Xem chi tiết trong [docs/HANDOFF_GIA_BAO.md](docs/HANDOFF_GIA_BAO.md).
  - **Bên kiểm chứng và cải tiến:** kiểm tra kết quả của Bảo, thiết kế và chạy cải tiến trên cùng pipeline.
- **Thông tin dự án:**
  - Hạn nộp đồ án: `31/12/2026`
  - Deadline phần tái hiện & kiểm tra kết quả (Gia Bảo): `19/12/2026` (6 ngày từ 13/12/2026)
  - GPU có sẵn: Local *(Gia Bảo cập nhật cấu hình nếu chạy cục bộ)* hoặc Google Colab T4 (16 GB VRAM, dùng 4-bit quantization)
  - Mô hình giải thích sẽ dùng: `Qwen/Qwen3-8B` (4-bit NF4, tắt thinking mode `enable_thinking=False`; dự phòng `Qwen/Qwen3-4B` nếu T4 chậm)
  - Ngân sách API: `0 USD` (chạy cục bộ / Colab T4; không dùng API trả phí ở giai đoạn tái hiện)

## 2. Bài báo trong một trang

- **Vấn đề:** LLM giải thích đáp án bằng ngôn ngữ tự nhiên nhưng lời giải thích thường không phản ánh lý do thật. Đo độ trung thực bằng cách xóa token không dùng được, vì nội dung then chốt của lời giải thích thường không nằm trong đầu vào.
- **Ý tưởng:** cho một LLM viết gợi ý trái ngược $\neg E_{\text{NL}}$ của lời giải thích $E_{\text{NL}}$, thêm vào câu hỏi, hỏi lại mô hình đích. Đáp án đổi nghĩa là $E_{\text{NL}}$ nắm thông tin mô hình thật sự dùng:

```text
S_E = f(X) - f(X | ¬E_NL)
```

- **Vai trò:** `f` là mô hình đích (Vicuna-7B, Phi-2). `g_E` là mô hình giải thích (GPT-3.5-Turbo, Claude-2), cũng viết gợi ý trái ngược. Giải thích hậu nghiệm: `E = g_E(·, X, Y)`, `Y = f(X)`.
- **Thuật toán 1 (tinh chỉnh giải thích):** sinh `E` bằng prompt viết tay, chấm `S_E`, thêm `(E, S_E)` vào quỹ đạo, đưa quỹ đạo cho `g_E` để sinh `E` mới điểm cao hơn. Tối đa 20 bước hoặc dừng khi đáp án đảo.
- **Thuật toán 2 (tối ưu prompt kích hoạt):** tối ưu chính prompt sinh giải thích; điểm của prompt = trung bình `S_E` trên một tập mẫu giữ lại.
- **Dữ liệu chính:** ECQA (500 mẫu đầu), TriviaQA-Long (300 bộ từ LongBench), Balanced COPA (500). Phụ: MedMCQA, Social-IQA, XCOPA.
- **Baseline:** SelfExp, Self-consistency (CoT).
- **Chỉ số:** fidelity (`S_E`) và truthfulness (so với giải thích chuẩn của người; chấm bằng GPT-4o, RoBERTa-Large NLI, XLNet-Large NLI gán nhãn giống / khác / không liên quan).

## 3. Kết quả mục tiêu (đối chiếu xu hướng, không cần khớp từng số)

- **MedMCQA, fidelity (Bảng 6):** SelfExp `0,6956`; Self-consistency `0,4715`; FaithLM `0,9565`.
- **Mô hình đích lớn hơn (Bảng 7, ban đầu → sau tối ưu):** GPT-3.5 ECQA `0,200 → 0,733`, COPA `0,400 → 0,800`; Claude-2 ECQA `0,600 → 0,667`, COPA `0,433 → 0,633`. Mọi giá trị là bội của `1/30` (~30 mẫu/ô).
- **Chất lượng gợi ý trái ngược (§4.5, Hình 7 & 11):** tới `86%` (ECQA) và `82%` (COPA) được NLI xếp nghĩa đối lập (100 mẫu).
- **Đường cong theo bước (Hình 3, 8):** FaithLM cao nhất, đi lên và gần hội tụ ở bước 20. TriviaQA-Long rất thấp (~0,1–0,4).
- **Tái hiện đạt** khi xu hướng khớp (FaithLM cao hơn hai baseline trên ECQA và COPA, trung bình 3 seed) và mọi khác biệt được ghi lại.

## 4. Mã nguồn chính thức (`ynchuang/FaithLM`): đã kiểm chứng toàn bộ

Repo: https://github.com/ynchuang/FaithLM (5 commit; bản arXiv v4 ghi `ynchuang/xLLM`). Đã đọc toàn bộ 4 file nguồn:

- `main_local.py` (375 dòng): Thuật toán 1.
- `main_global.py` (292 dòng): Thuật toán 2 (`--xai_iter` mặc định `3`, `--round_xai_iter` mặc định `10`, `--ques_sample` mặc định `15`, `--temp_exp` `float=0.9`, không seed, không dừng sớm, bare `except:`).
- `model/predictor.py` (471 dòng): checkpoint `lmsys/vicuna-7b-v1.5`, `microsoft/phi-2`, `claude` (`claude-2`); `diff_task_score_ecqa`, `diff_task_score_trivaqa`.
- `model/explainer.py` (177 dòng): `reponse_xai_model` (Azure `gpt35turbo`, Anthropic `claude-2`, local `phi`), các hàm tạo prompt.
- **Không có ở thư mục gốc:** requirements, cấu hình, dữ liệu, baseline, đánh giá truthfulness, đánh giá chất lượng gợi ý, vẽ biểu đồ.

**Lỗi và cạm bẫy đã xác minh trực tiếp:**

1. `main_local.py:140–141`: `ques_idx_start` và `ques_idx_end` cùng mặc định `40` → chạy 0 mẫu.
2. `main_local.py:138`: `--temp_exp` khai báo `int` nhưng `default=0.01` (`explainer.py` chỉ dùng biến này cho `phi`; GPT-3.5 cứng `0.9`, Claude không truyền).
3. `main_local.py:350`: dừng sớm chỉ kiểm tra ở `iter % 5 == 0` với `sum(scores_list) != 0` (khác bài: dừng ngay khi đáp án đảo).
4. `main_local.py:363`: điều kiện từ chối `iter%5 == 0 and ("apologize" in exp_reply) or ("Unfortunately" in exp_reply)` lỗi ưu tiên toán tử.
5. `main_local.py:11` & `model/*.py`: import `load_metric` (lỗi trên `datasets>=3`) và `import ipdb` không dùng.
6. `main_local.py:106,126` & `main_global.py:81`: **ĐÃ XÁC NHẬN** — `train_dict['answer'] = [opt[answer[idx]] for opt in option]` trong vòng `for` làm sai toàn bộ đáp án chuẩn COPA/XCOPA. Phải sửa thành `option[i][answer[i]]`.
7. `main_local.py:112,124`: XCOPA cố định `it` và chuỗi `'writen in Italian'`.
8. `main_local.py:370–374`: file `.json` ghi `str(dict)` không phải JSON/JSONL hợp lệ.
9. `main_local.py:162–168`: prompt giải thích gần Hình 14 hơn Bảng 8 (có thẻ `<EXP>`).
10. `main_local.py:18–39`: ECQA đọc toàn bộ tập `train`; bài chỉ dùng 500 mẫu đầu.
11. `main_global.py:167–168`: nhánh `args.data == "copa"` gọi nhầm `preprocess_ecqa()` thay vì `preprocess_copa()`.
12. `model/predictor.py:223–471`: `diff_task_score_*` **không** tính độ lệch xác suất và **không** đo đảo đáp án `f(X) != f(X | ¬E)`; thực tế nó tính `abs(acc(f(X), gt) - acc(f(X | ¬E), gt))` so với `gt`, đồng thời fallback `if ans_gt[i] in ans` rò rỉ `gt` vào parser. TriviaQA dùng nhãn `### Goal:` thay vì `### Hint:`.
13. `model/predictor.py` & `explainer.py`: `model.generate()` truyền `temperature` mà thiếu `do_sample=True`; Azure GPT-3.5 truyền prompt dưới `"role": "assistant"` bằng SDK cũ; `load_model` không có nhánh `gpt35`.
14. `main_local.py:325,359`: `exp_reply` đổi kiểu từ `list[str]` (bước 0) sang `str` (bước >= 1).
15. Bài báo Bảng 9 (Phụ lục I): prompt truthfulness ghi trùng `(G-2) irrelevant contents` và `(G-3) irrelevant contents`.

## 5. Các điểm bài và mã không khớp

Chi tiết đầy đủ và trạng thái chốt của nhóm nằm trong [DECISIONS.md](DECISIONS.md). Mọi thay đổi phải ghi lại vào `DECISIONS.md` (lựa chọn, lý do, ngày, người quyết định).

## 6. Cấu trúc repo

```text
.
├── README.md                 # cách cài đặt và chạy ECQA từ đầu
├── AGENTS.md                 # chính là tệp ngữ cảnh này
├── DECISIONS.md              # bảng quyết định (mục 5)
├── RUNLOG.md                 # mỗi lần chạy lớn một dòng
├── requirements.txt          # phiên bản đã ghim
├── pyproject.toml            # đóng gói cục bộ (pip install -e .)
├── .gitignore                # results/, reference/, khóa API, cache
├── docs/
│   └── HANDOFF_GIA_BAO.md    # tài liệu bàn giao đã kiểm chứng
├── configs/
│   ├── default.yaml
│   └── ecqa_pilot.yaml
├── data/
│   └── golden20.jsonl        # 20 mẫu vàng (thay thế placeholder bằng 10 ECQA + 10 COPA thật ở M2)
├── src/faithlm/
│   ├── config.py             # nạp YAML, xác thực khóa, băm cấu hình
│   ├── data.py               # loader ecqa, copa, trivaqa, social, xcopa (sửa lỗi nhãn COPA)
│   ├── io.py                 # schema JSONL, ghi và đọc kết quả
│   ├── models/
│   │   ├── target.py         # mô hình đích (HF cục bộ, 4-bit nếu cần)
│   │   └── explainer.py      # mô hình giải thích (cục bộ hoặc API)
│   ├── hints.py              # generate_hint, hook hint_postprocess
│   ├── fidelity.py           # fidelity() với score_mode prob_diff và flip, should_stop()
│   ├── optimize.py           # Thuật toán 1; Thuật toán 2 để sau
│   ├── mock.py               # explain() và fidelity() giả để làm song song
│   ├── baselines/            # selfexp.py, selfconsistency.py
│   ├── eval/                 # truthfulness.py, hint_quality.py, plots.py
│   └── improvements/         # phần của bên kiểm chứng, bật bằng cờ cấu hình
├── scripts/                  # run_alg1.py, run_baselines.py, eval_truthfulness.py, make_report.py
├── tests/                    # test_interfaces.py, test_data_labels.py, test_stop_rule.py, test_fidelity_examples.py
├── results/                  # raw/ và figures/, không commit
└── reference/                # bản clone ynchuang/FaithLM chỉ để đọc, không commit
```

## 7. Hợp đồng giao diện

Chữ ký hàm và schema **không đổi sau mốc M2**; cần đổi thì ghi vào `DECISIONS.md` và báo bên kia.

```python
def explain(question: str, answer: str, history: list[dict], cfg: dict) -> str: ...
def fidelity(question: str, answer: str, explanation: str, cfg: dict) -> dict:
    # {'score': float, 'flipped': bool, 'hint': str, 'new_answer': str}
def hint_postprocess(explanation: str, hint: str, cfg: dict) -> str: return hint
def should_stop(step: int, scores: list[float], flips: list[bool], cfg: dict) -> bool: ...
```

**JSONL, mỗi dòng một bước của một mẫu:** `run_id`, `dataset`, `idx`, `question`, `gt_answer`, `pred_answer`, `step`, `explanation`, `hint`, `new_answer`, `score`, `flipped`, `score_mode`, `stop_rule`, `target_model`, `explainer_model`, `hint_model`, `seed`, `config_hash`.

**Khóa cấu hình YAML:** `dataset`, `idx_start`, `idx_end`, `target_model`, `explainer_model`, `hint_model`, `steps` (20), `stop_rule`, `score_mode`, `target_temperature`, `explainer_temperature` (0.9), `explainer_top_p` (0.9), `seed`, `output_dir`, `use_hint_filter` và `separate_hint_model` (cờ của bên kiểm chứng, mặc định `false`).

## 8. Kế hoạch theo mốc & Ưu tiên

Xem bảng chi tiết trong [docs/HANDOFF_GIA_BAO.md](docs/HANDOFF_GIA_BAO.md) (mục 8 và mục 9).

- **Bắt buộc:** Thuật toán 1 trên ECQA và COPA; hai baseline; đánh giá chất lượng gợi ý trên 100 mẫu; 3 seed.
- **Nên làm:** TriviaQA-Long; truthfulness trên ECQA; hai mô hình giải thích khác nhau; cả hai `score_mode`.
- **Có thể làm:** Thuật toán 2 và chuyển giao; MedMCQA; mô hình đích lớn hơn; thí nghiệm nhiệt độ và top-p.
- Thiếu thời gian thì cắt từ nhóm "Có thể làm", **không bao giờ cắt** baseline hay 3 seed.

## 9. Hướng cải tiến (bên kiểm chứng; chỉ chừa hook, không sửa lõi)

1. Lọc gợi ý trái ngược bằng NLI qua `hint_postprocess` (`use_hint_filter: true`): loại hoặc sinh lại gợi ý không thật sự mâu thuẫn (bài còn ~14–18% không mâu thuẫn; Hình 18, trường hợp 3).
2. Kiểm soát tính vòng tròn (cùng LLM viết giải thích và gợi ý): thử giải thích ngẫu nhiên, tách `hint_model` (`separate_hint_model: true`), đối chiếu đánh giá người.
3. Bổ sung so sánh simulatability với `S_E` mà §4.1 đề cập nhưng thiếu trong kết quả.
4. So sánh `score_mode`: tỉ lệ đảo đáp án (`flip`) vs. độ lệch xác suất (`prob_diff`).
5. Mở rộng sang XCOPA tiếng Việt (`vi`) — kiểm tra tránh trùng với dự án ngoài trước khi chọn.

## 10. Quy tắc làm việc cho agent

- **Không bịa số liệu.** Mọi số trong báo cáo phải truy được về một dòng ở `RUNLOG.md`.
- **Ghim phiên bản** mọi thư viện và ghi tên, phiên bản mô hình, ngày chạy.
- **Khóa API** chỉ đọc từ biến môi trường; không đưa vào tham số dòng lệnh, không commit.
- **Seed cố định** cho mỗi lần chạy; lưu nguyên văn mọi prompt đã dùng.
- **Chạy thử nhỏ trước** (20 mẫu vàng, rồi 50 mẫu); hỏi người dùng trước khi chạy tốn kém (nhiều mẫu, nhiều seed, API trả phí).
- **Lưu kết quả sau từng mẫu** để chạy tiếp được sau khi gián đoạn.
- **Không sao chép mã** từ repo của người khác (kể cả `ynchuang/FaithLM` và `lklong1551019/NLP_Final`); chỉ tham khảo ý tưởng và ghi nguồn.
- **Dừng lại và hỏi người dùng** các thông tin còn thiếu ở mục 1 trước khi viết mã gọi mô hình thật hoặc API.

## 11. Nguồn

- Bài báo (ACL EACL 2026): https://aclanthology.org/2026.eacl-long.177.pdf
- Bản arXiv v4: https://arxiv.org/abs/2402.04678v4
- Mã gốc (chỉ tham khảo): https://github.com/ynchuang/FaithLM
- Tài liệu bàn giao cho Gia Bảo: [docs/HANDOFF_GIA_BAO.md](docs/HANDOFF_GIA_BAO.md)
