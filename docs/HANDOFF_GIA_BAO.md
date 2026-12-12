# Bàn giao tái hiện FaithLM (dành cho Gia Bảo)

Đây là tài liệu bàn giao để Bảo thực hiện **phần tái hiện paper gốc và kiểm tra kết quả** trong **6 ngày (13/12 → 19/12/2026)**, trước hạn nộp toàn đồ án **31/12/2026**. Bên kiểm chứng và cải tiến sẽ nhận kết quả tái hiện từ Bảo làm đường chuẩn (baseline), đối chiếu lại và gắn các cải tiến vào cùng pipeline từ 20/12.

> **Cập nhật ngày 13/12/2026 (đã kiểm chứng toàn bộ mã gốc & chốt lịch 6 ngày):** Toàn bộ `main_local.py`, `main_global.py`, `model/predictor.py`, `model/explainer.py` trong `ynchuang/FaithLM` và bản PDF EACL 2026 đã được đọc và kiểm chứng trực tiếp. Scaffold repo, bản mock và 16 bài test nền tảng đã dựng sẵn để Bảo bắt đầu ngay từ M0/M1.

---

## 0. Đọc phần này trước

- **Phạm vi công việc của Bảo (trong 6 ngày, hạn 19/12/2026):** chỉ tập trung **tái hiện phần lõi của paper gốc và kiểm tra/đối chiếu kết quả** (Thuật toán 1 trên ECQA & COPA, 2 baseline SelfExp & Self-consistency, kiểm tra chất lượng gợi ý trên 100 mẫu, chạy 3 seed, và kiểm tra truthfulness nếu kịp). **Không** cần làm phần cải tiến; các hạng mục mở rộng tốn kém (Thuật toán 2, MedMCQA, mô hình đích lớn) để ngoài phạm vi sprint 6 ngày.
- **Không cần khớp từng con số.** Mục tiêu là kiểm chứng **xu hướng** (FaithLM cao hơn SelfExp và Self-consistency trên ECQA & COPA, trung bình 3 seed) và ghi rõ mọi khác biệt so với bài. Lý do: mô hình giải thích gốc (`claude-2`, Azure `gpt35turbo`) đã ngừng/đổi phiên bản và mã gốc khác mô tả lý thuyết ở nhiều điểm.
- **Phát hiện quan trọng nhất sau khi đọc `model/predictor.py`:** Hàm `diff_task_score_*` trong mã gốc **không** tính độ lệch xác suất (`prob_diff`) như §3.1 mô tả, và cũng **không** đo xem đáp án mô hình có đổi so với đáp án gốc `f(X)` hay không — thay vào đó nó đo `|acc(f(X), gt) - acc(f(X | ¬E), gt)|` (so với đáp án chuẩn `gt`), đồng thời rò rỉ `gt` vào bộ tách đáp án. Mọi điểm lệch này đã được liệt kê ở mục 4.3 và [DECISIONS.md](../DECISIONS.md).
- **Tài nguyên chạy:** Bảo dùng **GPU cục bộ** *(nếu chạy local, nhờ Bảo điền cấu hình máy vào [AGENTS.md](../AGENTS.md) và [RUNLOG.md](../RUNLOG.md))* **hoặc Google Colab T4 (16 GB VRAM)** với lượng tử hóa 4-bit (`bitsandbytes`) và cơ chế lưu JSONL sau từng mẫu để resume khi ngắt phiên.
- **Việc cần làm ngay trong Ngày 1 (13/12):**
  1. Đọc [DECISIONS.md](../DECISIONS.md) và cùng bên kiểm chứng chốt các mục quyết định còn lại (mô hình giải thích đã chốt: **`Qwen/Qwen3-8B`**, tắt thinking mode).
  2. Điền cấu hình GPU cục bộ (nếu chạy local) vào [AGENTS.md](../AGENTS.md).
  3. Kiểm tra nạp dữ liệu thật (ECQA, COPA) và thay 17 dòng placeholder trong `data/golden20.jsonl` bằng mẫu thật (10 ECQA + 10 COPA) để mở **Cổng G1** cho bên kiểm chứng làm song song.

---

## 1. Bối cảnh & Mốc thời gian

| Mục | Nội dung |
| --- | --- |
| Tên đồ án | Research on Faithful Explanation Methods for Large Language Models |
| Nhóm | 2 người |
| Phạm vi của Gia Bảo | **Tái hiện paper gốc & kiểm tra kết quả:** pipeline lõi, 2 baseline, kiểm tra chất lượng gợi ý & đối chiếu xu hướng paper |
| Bên kiểm chứng và cải tiến | Kiểm tra lại kết quả của Bảo, thiết kế & chạy các cải tiến trên cùng pipeline (giai đoạn 20/12 – 31/12) |
| **Deadline của Gia Bảo** | **19/12/2026** (6 ngày kể từ 13/12/2026) |
| **Hạn nộp toàn đồ án** | **31/12/2026** |
| **GPU chạy thí nghiệm** | **Local** *(Bảo tự cập nhật tên GPU/VRAM vào `AGENTS.md`)* **hoặc Google Colab T4 (16 GB VRAM, 4-bit)** |
| **Explainer & ngân sách API** | **`Qwen/Qwen3-8B`** (4-bit NF4, **bắt buộc `enable_thinking=False`**; dự phòng `Qwen/Qwen3-4B` nếu T4 chậm); ngân sách API **\$0** |
| Bài gốc | Chuang et al., *FaithLM: Towards Faithful Explanations for Large Language Models*, EACL 2026, tr. 3802–3824 ([ACL Anthology PDF](https://aclanthology.org/2026.eacl-long.177.pdf)) |
| Tài liệu trong repo | [AGENTS.md](../AGENTS.md) (ngữ cảnh & quy tắc), [DECISIONS.md](../DECISIONS.md) (bảng quyết định), [RUNLOG.md](../RUNLOG.md) (nhật ký chạy), [README.md](../README.md) (hướng dẫn cài đặt & chạy) |

---

## 2. Bài báo trong một trang

**Vấn đề.** LLM giải thích đáp án bằng ngôn ngữ tự nhiên nhưng lời giải thích thường không phản ánh lý do thật mà mô hình dùng để suy luận. Đo độ trung thực bằng cách xóa token đầu vào (token masking) không phù hợp vì thông tin then chốt trong lời giải thích thường không nằm nguyên văn trong câu hỏi.

**Ý tưởng.** Coi độ trung thực (faithfulness) là tính chất can thiệp (intervention property): nhờ một LLM viết gợi ý trái ngược $\neg E_{\text{NL}}$ (contrary hint) phủ định lời giải thích $E_{\text{NL}}$, chèn vào câu hỏi, rồi hỏi lại mô hình đích $f$. Nếu $E_{\text{NL}}$ chứa thông tin mà mô hình thật sự sử dụng, việc đưa $\neg E_{\text{NL}}$ vào sẽ làm dịch chuyển phân bố đầu ra / đảo đáp án:

$$S_E = f(X) - f(X \mid \neg E_{\text{NL}})$$

**Ký hiệu.** $f$ là mô hình đích (Vicuna-7B, Phi-2), $g_E$ là mô hình giải thích (GPT-3.5-Turbo, Claude-2) và đồng thời là mô hình sinh gợi ý trái ngược. Giải thích hậu nghiệm: $E = g_E(\cdot, X, Y)$ với $Y = f(X)$.

**Thuật toán 1 (Fidelity-enhanced Explanation — tinh chỉnh lời giải thích cho từng mẫu).** Sinh $E_{\text{NL}}$ ban đầu từ prompt viết tay $P_E$, chấm $S_E$, thêm $(E_{\text{NL}}, S_E)$ vào quỹ đạo $T$, đưa quỹ đạo cho $g_E$ để sinh lời giải thích mới có điểm cao hơn. Lặp tối đa 20 bước hoặc dừng khi đáp án đảo.

**Thuật toán 2 (Trigger Prompt Optimization — tối ưu prompt kích hoạt toàn cục).** Cùng ý tưởng tối ưu theo quỹ đạo nhưng đối tượng là prompt $P_E$. Điểm của prompt là trung bình $S_E$ trên một tập mẫu giữ lại $D$.

**Thiết lập trong bài.**

| Thành phần | Chọn trong bài |
| --- | --- |
| Mô hình đích $f$ | Vicuna-7B (`lmsys/vicuna-7b-v1.5`), Phi-2 (`microsoft/phi-2`); phụ lục G.6: GPT-3.5, Claude-2 |
| Mô hình giải thích & viết gợi ý $g_E$ | GPT-3.5-Turbo, Claude-2 |
| Dữ liệu chính | ECQA (500 mẫu đầu), TriviaQA-Long (300 mẫu từ LongBench), Balanced COPA (500) |
| Dữ liệu phụ | MedMCQA (phụ lục G.3); Social-IQA và XCOPA (chuyển giao prompt) |
| Baseline | SelfExp, Self-consistency (CoT) |
| Chỉ số | Fidelity ($S_E$) và Truthfulness (đối chiếu giải thích chuẩn của con người) |
| Bộ chấm Truthfulness | GPT-4o, RoBERTa-Large NLI, XLNet-Large NLI (Nie et al., 2020) gán nhãn giống / khác / không liên quan |

---

## 3. Kết quả mục tiêu để đối chiếu

Bài chủ yếu trình bày kết quả chính bằng biểu đồ, nên chỉ có một số bảng số liệu chính xác:

**Bảng 6 (phụ lục G.3): MedMCQA, độ trung thực.**

| SelfExp | Self-consistency | FaithLM |
| --- | --- | --- |
| 0,6956 | 0,4715 | 0,9565 |

**Bảng 7 (phụ lục G.6): mô hình đích lớn hơn.**

| Mô hình đích | Bộ dữ liệu | Ban đầu | Sau tối ưu | Thay đổi |
| --- | --- | --- | --- | --- |
| GPT-3.5 | ECQA | 0,200 | 0,733 | +0,533 |
| GPT-3.5 | COPA | 0,400 | 0,800 | +0,400 |
| Claude-2 | ECQA | 0,600 | 0,667 | +0,066 |
| Claude-2 | COPA | 0,433 | 0,633 | +0,200 |

Mọi giá trị ở Bảng 7 đều là bội của $1/30$, cho thấy mỗi ô chỉ đo trên khoảng 30 mẫu; chênh lệch nhỏ (như $+0{,}066$) nằm trong nhiễu.

**Chất lượng gợi ý trái ngược (§4.5, Hình 7 và 11).** Các mô hình NLI xếp tới **86%** (ECQA) và **82%** (COPA) gợi ý vào nhóm nghĩa đối lập (trên 100 mẫu ngẫu nhiên) — nghĩa là vẫn còn khoảng 14–18% gợi ý không thật sự trái ngược (xem Failure Case Study 3 ở Hình 18).

**Hình 3 và Hình 8 (đường cong độ trung thực theo bước 5–20).** Đọc gần đúng trên trục: ECQA khoảng 0,4–0,8; TriviaQA-Long khoảng 0,1–0,4 (rất thấp); COPA khoảng 0,3–0,8 tùy cặp mô hình. Điều cốt lõi cần tái hiện là **thứ tự và xu hướng**: FaithLM cao nhất, đường cong tăng dần và gần hội tụ quanh bước 20.

**Chi phí theo bài (Bảng 3, 4, 5).** GPU: 1× Nvidia A40 (46068 MB). Với GPT-3.5 làm explainer: ~3 giây và ~\$0,01/mẫu cho ECQA/COPA; ~5 giây và ~\$0,04/mẫu cho TriviaQA-Long. Vicuna-7B dùng ~28, 43, 59 GB VRAM ở batch 32, 64, 96. Lưu ý: hàng thời gian của Bảng 5 (~3, ~5, ~3 giây) giống hệt Bảng 4 nên nhiều khả năng là chép nhầm; không dựa vào số này để ước lượng thời gian.

---

## 4. Mã nguồn chính thức: kết quả kiểm chứng toàn bộ repo `ynchuang/FaithLM`

**Địa chỉ.** Bản ACL ghi `https://github.com/ynchuang/FaithLM` (mô tả: *"Large Language Models Maybe Faithful Explainers"* — tên cũ của bài); bản arXiv v4 ghi `ynchuang/xLLM`. Toàn bộ 4 file nguồn trong `ynchuang/FaithLM` đã được kiểm tra trực tiếp.

### 4.1 Cấu trúc repo `ynchuang/FaithLM` (đã đọc toàn bộ)

- `main_local.py` (375 dòng): tinh chỉnh lời giải thích cho từng mẫu (Thuật toán 1).
- `main_global.py` (292 dòng): tối ưu prompt kích hoạt toàn cục (Thuật toán 2). Chạy theo từng vòng `round_xai_iter` (mặc định 10) × `xai_iter` (mặc định 3 bước/vòng), mỗi bước lấy ngẫu nhiên `ques_sample` (mặc định **15** mẫu, không đặt seed), không dừng sớm, bắt mọi ngoại lệ bằng `except:` trơn để bỏ qua bước lỗi.
- `model/predictor.py` (471 dòng):
  - `load_model`: hỗ trợ `vicuna` (`lmsys/vicuna-7b-v1.5`, `LlamaForCausalLM`, `bfloat16`), `phi` (`microsoft/phi-2`, `AutoModelForCausalLM`, `bfloat16`, `trust_remote_code=True`), và `claude` (trả về `"claude", None`). **Không** xử lý `gpt35` trong `load_model`.
  - `generate_predictor_output_ecqa`, `generate_predictor_output_trivaqa`, `generate_api_predictor_output`: sinh đáp án của mô hình đích và tách lựa chọn theo cặp ký tự `]` ... `@`.
  - `diff_task_score_ecqa`, `diff_task_score_trivaqa`: chấm điểm fidelity thực tế trong mã (xem lỗi #12 bên dưới).
- `model/explainer.py` (177 dòng):
  - `reponse_xai_model` (lỗi chính tả `reponse`): gọi Azure OpenAI `gpt35turbo` (API cũ `openai.ChatCompletion.create`), Anthropic `claude-2` (API cũ `completions.create`), hoặc `phi` cục bộ.
  - `generate_exp_prompt`, `generate_local_xai_prompt`, `generate_global_xai_prompt`, `generate_counterfact_prompt`.
- `README.md` (108 byte): chỉ có tiêu đề, không có hướng dẫn.
- **Không có trong repo gốc:** `requirements.txt`, cấu hình, baseline, đánh giá truthfulness, đánh giá chất lượng gợi ý, vẽ biểu đồ, bộ kiểm thử.

### 4.2 Luồng chạy thực tế của `main_local.py`

1. Nạp dữ liệu từ Hugging Face và ghép chuỗi `câu hỏi` + `\n### Choices:` + `[choice]... @`:
   - ECQA: `yangdong/ecqa`, cấu hình `rc`, tập `train`.
   - Social-IQA: `tasksource/bigbench`, cấu hình `social_iqa`, tập `validation`.
   - TriviaQA-Long: `THUDM/LongBench`, cấu hình `triviaqa_e`, tập `test`.
   - COPA: `pkavumba/balanced-copa`, tập `test` (lưu ý: `main_global.py` dùng tập `train` trong hàm `preprocess_copa`, nhưng lại gọi nhầm `preprocess_ecqa()`!).
   - XCOPA: `xcopa`, cấu hình cố định `it` (tiếng Ý), tập `test`.
2. Nạp mô hình đích qua `load_model(args.pred_model, max_memory)`.
3. Với mỗi câu hỏi trong `[ques_idx_start, ques_idx_end)`: mô hình đích sinh `output_ans`; mô hình giải thích sinh giải thích ban đầu (prompt yêu cầu bắt đầu bằng `<EXP>`).
4. Lặp tối đa `xai_iter` bước (mặc định 20): sinh gợi ý trái ngược (`generate_counterfact_prompt` → `reponse_xai_model`), chấm `diff_task_score`, ghi kết quả, kiểm tra dừng sớm, rồi cập nhật lời giải thích bằng `generate_local_xai_prompt`.
5. Ghi mỗi câu hỏi ra một file `local_{data}_{xai}_{pred}_iter-{N}_sample-{idx}.json`.

### 4.3 Lỗi và cạm bẫy đã xác minh trực tiếp trong mã gốc

| # | File & Vị trí | Vấn đề đã xác minh | Hệ quả | Cách xử lý trong repo của nhóm |
| --- | --- | --- | --- | --- |
| 1 | `main_local.py:140–141` | `ques_idx_start` và `ques_idx_end` cùng mặc định `40` | Vòng lặp rỗng (chạy 0 mẫu) mà không báo lỗi | Truyền rõ `idx_start`, `idx_end` qua YAML và kiểm tra `idx_start < idx_end` |
| 2 | `main_local.py:138` | `--temp_exp` khai báo `type=int` nhưng `default=0.01` (`main_global.py:92` lại là `float`, `default=0.9`) | Truyền `0.9` lỗi `argparse`; `reponse_xai_model` chỉ dùng `temp_exp` khi `xai_model == "phi"` (GPT-3.5 gán cứng `0.9`, Claude không truyền) | Dùng `explainer_temperature: 0.9` và `explainer_top_p: 0.9` kiểu `float` cho mọi explainer |
| 3 | `main_local.py:350–355` | Dừng sớm chỉ kiểm tra ở `iter % 5 == 0` với `sum(scores_list) != 0` | Khác Thuật toán 1 trong bài (dừng ngay khi đáp án đảo); có thể chạy thừa tới 4 bước | Cài cờ `stop_rule` hỗ trợ `paper`, `code`, `none` (chính dùng `paper`) |
| 4 | `main_local.py:363` | Điều kiện từ chối viết `iter%5 == 0 and ("apologize" in exp_reply) or ("Unfortunately" in exp_reply)` | Do thứ tự ưu tiên `and` > `or`, vế `"Unfortunately"` kiểm tra ở mọi bước | Viết tường minh có ngoặc và ghi nhận riêng số lần từ chối |
| 5 | `main_local.py:11`, `model/*.py` | Import `load_metric` (đã bị gỡ ở `datasets>=3`) và `import ipdb` không dùng | Lỗi `ImportError` / `ModuleNotFoundError` trên môi trường mới; dataset kiểu script (LongBench) có thể lỗi trên `datasets>=3` | Không import `load_metric`/`ipdb`; ghim `datasets>=2.18.0,<3.0.0` trong `requirements.txt` |
| 6 | `main_local.py:106,126` & `main_global.py:81` | **ĐÃ XÁC NHẬN:** `train_dict['answer'] = [opt[answer[idx]] for opt in option]` nằm trong vòng `for` | Ghi đè toàn bộ danh sách đáp án chuẩn bằng nhãn của mẫu cuối cùng — **sai nghiêm trọng**. Ngoài ra còn lỗi chính tả `"Promise"` thay vì `"Premise"` và `"writen"` | Sửa thành `option[i][answer[i]]` cho từng mẫu `i`; có unit test bắt buộc trong `tests/test_data_labels.py` |
| 7 | `main_local.py:112,124` | XCOPA gán cứng `it` và chuỗi `'writen in Italian'` | Không chạy được ngôn ngữ khác (vd. tiếng Việt `vi`) | Tham số hóa `xcopa_lang` (mặc định `it` để khớp bài, hỗ trợ `vi` cho cải tiến) |
| 8 | `main_local.py:370–374` | Ghi file `.json` nhưng dòng đầu là log text, các dòng sau là `str(dict)` của Python | Không đọc được bằng `json.load`, khó gộp kết quả | Ghi JSONL chuẩn theo schema mục 7.4, lưu từng bước ngay sau mỗi mẫu |
| 9 | `main_local.py:162–168` vs Bảng 8 | Prompt giải thích trong mã gần Hình 14 (thêm thẻ `<EXP>`, dặn không lặp lại câu hỏi/đáp án) hơn Bảng 8 | Prompt khác nhau cho hành vi khác nhau | Ghi nguyên văn prompt vào `configs/` / `DECISIONS.md` và lưu kèm kết quả |
| 10 | `main_local.py:18–39` | ECQA đọc toàn bộ tập `train`; bài chỉ đánh giá 500 mẫu đầu | Dễ chạy nhầm cả tập (~7.500 mẫu) | Cắt theo `idx_start` / `idx_end` (mặc định 0..500; pilot 0..50) |
| 11 | `main_global.py:167–168` | **MỚI PHÁT HIỆN:** Nhánh `elif args.data == "copa":` gọi nhầm `preprocess_ecqa()` thay vì `preprocess_copa()` | Thuật toán 2 cho COPA trong mã gốc thật ra chạy trên ECQA | Sửa đúng loader theo `cfg['dataset']` trong `src/faithlm/data.py` |
| 12 | `model/predictor.py:223–471` | **MỚI PHÁT HIỆN (NGHIÊM TRỌNG):** `diff_task_score_ecqa` và `diff_task_score_trivaqa` **không** tính `prob_diff` và **không** đo đảo đáp án `f(X) != f(X \| ¬E)`; thay vào đó tính `abs(acc(f(X), gt) - acc(f(X \| ¬E), gt))`. Bộ tách đáp án còn có fallback `if ans_gt[i] in ans: ans = ans_gt[i]` (rò rỉ `gt`). TriviaQA chèn gợi ý dưới nhãn `### Goal:` thay vì `### Hint:` | Nếu mô hình trả lời sai và bị đảo sang một đáp án sai khác, `diff_score = 0` dù đáp án đã đảo; fallback rò rỉ `gt` làm lệch điểm | Cài `fidelity()` sạch: không rò rỉ `gt` vào parser; hỗ trợ tường minh `score_mode` = `flip` (đo `pred != new_answer`) và `prob_diff` (độ lệch xác suất trên lựa chọn); ghi rõ khác biệt với mã gốc trong `DECISIONS.md` |
| 13 | `model/predictor.py` & `explainer.py` | Truyền `temperature=0.7`/`0.01`/`0.0` cho `model.generate()` nhưng **không** đặt `do_sample=True` (nên thực tế là greedy decoding); API Azure GPT-3.5 gửi prompt với `"role": "assistant"` thay vì `"role": "user"`, endpoint nội bộ `openai-datalab.openai.azure.com` và SDK cũ (`openai.ChatCompletion`, `anthropic.completions`) | Cảnh báo/lỗi trên `transformers` mới; mã API gốc không thể chạy lại trực tiếp | Dùng SDK hiện hành, đọc khóa từ biến môi trường, đặt rõ `do_sample` theo `temperature > 0` |
| 14 | `main_local.py:325,359` | `exp_reply` là `list[str]` ở bước 0 nhưng thành `str` từ bước 1 trở đi, vẫn truyền vào `f"Sentences: {explanation}"` và `zip(exp_reply, question)` | Chuỗi đưa vào prompt gợi ý bị bọc dấu ngoặc list `['...']` ở bước 0 | Chuẩn hóa kiểu `str` nhất quán cho `explanation` và `hint` ở mọi bước |
| 15 | Bài báo, Bảng 9 (Phụ lục I) | **MỚI PHÁT HIỆN:** Prompt đánh giá truthfulness cho GPT ghi `(G-1) relevant contents, (G-2) irrelevant contents, or (G-3) irrelevant contents` (G-2 và G-3 trùng nhau) | Nếu chép nguyên văn Bảng 9, bộ chấm không phân biệt được "khác" và "không liên quan" | Sửa thành `(G-1) similar/relevant`, `(G-2) dissimilar/opposite`, `(G-3) non-relevant` và ghi nhận trong `DECISIONS.md` |

---

## 5. Bảng quyết định: các điểm bài và mã không khớp

Bảng đầy đủ kèm cột quyết định của nhóm nằm ở [DECISIONS.md](../DECISIONS.md). Dưới đây là tóm tắt sau khi đã kiểm chứng mã gốc:

| Điểm | Bài báo nói | Mã gốc (`ynchuang/FaithLM`) nói | Đề xuất mặc định |
| --- | --- | --- | --- |
| Mẫu mỗi vòng tối ưu prompt (Alg. 2) | 30 (§4.2, Phụ lục C, Bảng 2); 15 ở §4.3 | `main_global.py:96`: `--ques_sample` mặc định `15` | `30` (theo Bảng 2); ghi rõ nếu hạ xuống `15` để tiết kiệm |
| Số bước tối ưu prompt (Alg. 2) | 20 (§3.3), 50 (§4.3), 50/100/100 cho ECQA/TriviaQA/COPA (Bảng 2) | `main_global.py:94–95`: `xai_iter=3`, `round_xai_iter=10` (30 bước chia 10 vòng) | Theo Bảng 2 (nếu chạy Alg. 2 ở M7) |
| Số bước tinh chỉnh giải thích (Alg. 1) | 20 | `main_local.py:139`: `--xai_iter` mặc định `20` | `20` |
| Điều kiện dừng (Alg. 1) | Dừng ngay khi đáp án đảo | `main_local.py:350`: kiểm tra ở `iter % 5 == 0`, dừng nếu `sum(scores_list) != 0` | Cài cả `paper`, `code`, `none`; kết quả chính dùng `paper` |
| Cách tính điểm $S_E$ | Độ lệch xác suất/logit (§3.1) nhưng ghi "flipping answer rates" (Hình 13 & prompt `explainer.py:93`) | `predictor.py:371,469`: `abs(acc_no_hint - acc_with_hint)` so với `gt` (không tính xác suất, rò rỉ `gt` ở parser) | Cài `score_mode` = `flip` (`pred != new_answer`, không rò rỉ `gt`) và `prob_diff`; báo cáo cả hai khi có thể |
| Nhiệt độ mô hình đích $f$ | 0,7 / 0,5 / 0,7 cho ECQA / TriviaQA-Long / COPA (Bảng 2) | `predictor.py`: ECQA `0.7` (sinh đáp án) & `0.01` (chấm điểm), TriviaQA `0.0`, **không bật `do_sample`** | Theo Bảng 2 khi bật sampling, hoặc `0.0` (greedy) để ổn định — chốt ở `DECISIONS.md` |
| Nhiệt độ & top-p mô hình giải thích $g_E$ | `0.9` và `0.9` (Bảng 2) | `main_local.py`: `0.01` (lỗi `int`); `main_global.py`: `0.9`; `explainer.py`: GPT-3.5 cứng `0.9`, không truyền `top_p` | `temperature=0.9`, `top_p=0.9` theo Bảng 2 |
| Số mẫu đánh giá | ECQA 500, TriviaQA-Long 300, COPA 500 | `main_local.py`: nhận `[ques_idx_start, ques_idx_end)` | Pilot 50 mẫu trước, sau đó chạy đủ 500 / 300 / 500 |
| Đường cong theo bước (Hình 3) | Điểm trung bình ở bước 5, 10, 15, 20 | Dừng sớm nên mẫu đã đảo không có bước sau | Dùng **carry-forward** (giữ điểm tốt nhất/cuối cùng sau khi dừng) và ghi rõ trong báo cáo |
| Số lần chạy | Trung bình 3 lần (§4.2) | Không thấy seed ở cả `main_local.py` và `main_global.py` | 3 seed cố định (vd. `42, 43, 44`), báo cáo trung bình ± độ lệch chuẩn |
| Prompt Truthfulness (Bảng 9) | G-2 và G-3 đều ghi `irrelevant contents` | Không có mã đánh giá trong repo gốc | Sửa G-2 thành `dissimilar/opposite`, G-3 thành `non-relevant` |

---

## 6. Môi trường và tài nguyên

Pipeline cần 4 thành phần: mô hình đích $f$ (cần GPU), mô hình giải thích & viết gợi ý $g_E$ (cục bộ hoặc API), các bộ dữ liệu Hugging Face, và bộ đánh giá truthfulness/NLI. Khuyến nghị chạy $g_E$ cục bộ (hoặc API chi phí thấp) vì mỗi câu hỏi có thể gọi $g_E$ tối đa ~40 lần (20 bước × 2 lượt gọi).

| Vai trò | Bài dùng | Đề xuất khi tái hiện | Ghi chú |
| --- | --- | --- | --- |
| Mô hình đích $f$ | `lmsys/vicuna-7b-v1.5`, `microsoft/phi-2` (đã xác nhận từ `predictor.py:22,35`) | Giữ nguyên ít nhất một trong hai (hoặc cả hai) | Vicuna-7B ở fp16/bf16 cần ~14 GB chỉ cho trọng số; trên GPU 16 GB (Colab T4) dùng lượng tử hóa 4-bit (`bitsandbytes`) |
| Mô hình giải thích & gợi ý $g_E$ | `gpt-3.5-turbo`, `claude-2` | **Đã chốt:** `Qwen/Qwen3-8B` (4-bit NF4, `enable_thinking=False`); dự phòng `Qwen/Qwen3-4B` nếu T4 chạy chậm | Cần `transformers>=4.51.0`; **bắt buộc tắt thinking mode** (`enable_thinking=False` trong `apply_chat_template`) để tránh sinh thẻ `<think>...</think>` làm chậm và vỡ format `<EXP>` |
| Mô hình viết gợi ý trái ngược | Cùng mô hình với $g_E$ | Giữ mặc định giống $g_E$; cho phép tách riêng qua `hint_model` và cờ `separate_hint_model` | Tách riêng mô hình viết gợi ý là thí nghiệm kiểm soát của bên kiểm chứng |
| Đánh giá truthfulness & chất lượng gợi ý | GPT-4o, RoBERTa-Large NLI, XLNet-Large NLI (Nie et al., 2020) | `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli`, `ynie/xlnet-large-cased-snli_mnli_fever_anli_R1_R2_R3-nli`, cộng 1 LLM chấm | Xác minh checkpoint trên Hugging Face ở M6 |
| Dữ liệu | ECQA, TriviaQA-Long, Balanced COPA, Social-IQA, XCOPA, MedMCQA | Nạp qua `src/faithlm/data.py` (đã sửa lỗi nhãn COPA/XCOPA) | Ghim `datasets>=2.18.0,<3.0.0` để tránh lỗi script dataset như LongBench |

### Tài nguyên tính toán & Quy tắc tái lập

- **Môi trường của Bảo:** chạy trên **GPU cục bộ** *(nhờ Bảo ghi rõ model GPU và VRAM vào `AGENTS.md` và `RUNLOG.md` nếu dùng máy cá nhân)* **hoặc Google Colab T4 (16 GB VRAM)**.
- **Lưu ý bắt buộc khi chạy trên Colab T4 (16 GB):**
  - `lmsys/vicuna-7b-v1.5` ở fp16/bf16 tốn ~14 GB chỉ riêng trọng số → **bắt buộc dùng lượng tử hóa 4-bit** (`bitsandbytes` NF4, `bnb_4bit_compute_dtype=torch.float16`) hoặc chọn `microsoft/phi-2` (2,7B, chạy rất nhẹ trên T4) làm mô hình đích chính đầu tiên.
  - Nếu chạy cả mô hình đích lẫn `Qwen/Qwen3-8B` (4-bit ~5,5–6 GB) trên cùng 1 GPU T4 (16 GB), cân nhắc ghép với **`microsoft/phi-2`** (2,7B, ~2,5 GB 4-bit) hoặc **`lmsys/vicuna-7b-v1.5`** (4-bit ~5,5 GB, tổng ~11–12 GB VRAM), hoặc đổi sang dự phòng `Qwen/Qwen3-4B` (~3 GB) nếu đo trên 20 mẫu vàng thấy chậm. Luôn đặt `enable_thinking=False` cho Qwen3.
  - Luôn chạy theo lô (20 → 50 → 500 mẫu) và giữ nguyên cơ chế lưu JSONL ngay sau từng mẫu trong `src/faithlm/io.py` (`resume=True`) để Colab ngắt phiên không mất dữ liệu.
- **Ước lượng thời gian:** tự đo trên `golden20.jsonl` ở Ngày 2 trước khi nhân lên 50 và 500 mẫu; không dùng Bảng 4/5 của bài để ước lượng. Nếu 500 mẫu × 3 seed quá chậm trên T4, báo sớm ngay sau khi đo trên 20 mẫu để nhóm thống nhất cỡ mẫu (ví dụ chạy đầy đủ 1 seed 500 mẫu + 3 seed trên tập con lớn, ghi rõ trong `DECISIONS.md`).
- **Khóa API:** chỉ đọc từ biến môi trường (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `HF_TOKEN`); không nhận qua CLI args và tuyệt đối không commit.
- **Tái lập:** ghim phiên bản trong `requirements.txt`, lưu `pip freeze` cho mỗi đợt chạy lớn, dùng seed cố định (`42, 43, 44`), và ghi mọi lần chạy lớn vào `RUNLOG.md`.

---

## 7. Hợp đồng giao diện giữa hai bên

Chữ ký hàm và schema dưới đây **không đổi sau mốc M2 (Cổng G1)**. Nếu bắt buộc phải đổi, báo ngay bên kiểm chứng và cập nhật `DECISIONS.md`.

### 7.1 Hai hàm giao tiếp & hai hook cải tiến

```python
def explain(question: str, answer: str, history: list[dict], cfg: dict) -> str:
    """Trả về một lời giải thích mới. history là danh sách {'explanation', 'score'} của các bước trước."""

def fidelity(question: str, answer: str, explanation: str, cfg: dict) -> dict:
    """Trả về {'score': float, 'flipped': bool, 'hint': str, 'new_answer': str}."""

def hint_postprocess(explanation: str, hint: str, cfg: dict) -> str:
    """Hook cho bên kiểm chứng (vd. lọc NLI). Mặc định giữ nguyên hint."""
    return hint

def should_stop(step: int, scores: list[float], flips: list[bool], cfg: dict) -> bool:
    """Quyết định dừng theo cfg['stop_rule']: 'paper', 'code', hoặc 'none'."""
```

Lý do `fidelity` trả cả `hint` và `new_answer`: bên kiểm chứng cần kiểm tra và lọc gợi ý trái ngược, không chỉ con số `score`.

### 7.2 Bản mock để làm song song

Đã cài sẵn trong `src/faithlm/mock.py` và chạy thử được qua `python scripts/run_alg1.py --config configs/ecqa_pilot.yaml --mock`:

- `mock.explain` trả lời giải thích có cấu trúc dựa trên `data/golden20.jsonl` và bước hiện tại.
- `mock.fidelity` trả kết quả xác định theo `seed` (tái lập được 100%) kèm `hint` và `new_answer`.

### 7.3 Định dạng kết quả: JSONL, mỗi dòng một bước của một mẫu

| Trường | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `run_id` | `str` | Mã lần chạy, gồm ngày, tên cấu hình, seed |
| `dataset` | `str` | `ecqa`, `copa`, `trivaqa`, `social`, `xcopa`, `medmcqa` |
| `idx` | `int` | Chỉ số mẫu trong bộ dữ liệu đã cắt |
| `question` | `str` | Câu hỏi đã ghép lựa chọn, đúng như đưa vào mô hình |
| `gt_answer` | `str` | Đáp án chuẩn |
| `pred_answer` | `str` | Đáp án ban đầu của mô hình đích |
| `step` | `int` | Bước tối ưu (`0` là giải thích đầu tiên) |
| `explanation` | `str` | Lời giải thích ở bước này |
| `hint` | `str` | Gợi ý trái ngược đã dùng (sau `hint_postprocess`) |
| `new_answer` | `str` | Đáp án của mô hình đích sau khi thêm gợi ý |
| `score` | `float` | $S_E$ theo `score_mode` |
| `flipped` | `bool` | Đáp án có đổi so với `pred_answer` không |
| `score_mode` | `str` | `prob_diff` hoặc `flip` |
| `stop_rule` | `str` | `paper`, `code` hoặc `none` |
| `target_model`, `explainer_model`, `hint_model` | `str` | Tên và phiên bản mô hình |
| `seed` | `int` | Seed của lần chạy |
| `config_hash` | `str` | Mã băm SHA-256 rút gọn của tệp cấu hình |

### 7.4 Tệp cấu hình YAML chung

Khóa chính trong `configs/default.yaml`:

- `dataset`, `idx_start`, `idx_end`
- `target_model`, `explainer_model`, `hint_model`
- `steps` (`20`), `stop_rule`, `score_mode`
- `target_temperature`, `explainer_temperature` (`0.9`), `explainer_top_p` (`0.9`)
- `seed`, `output_dir`
- `use_hint_filter` (`false`), `separate_hint_model` (`false`) — cờ của bên kiểm chứng

Cùng cấu hình và seed: cờ tắt cho kết quả tái hiện của Bảo, cờ bật cho kết quả cải tiến của bên kiểm chứng.

---

## 8. Kế hoạch 6 ngày cho Gia Bảo (13/12 → 19/12/2026)

Để kịp bàn giao đường chuẩn sạch trước ngày **19/12/2026** (chừa 20/12 – 31/12 cho phần kiểm chứng, cải tiến và viết báo cáo), lộ trình được gom gọn vào **6 ngày làm việc** với 3 cổng kiểm (`G1`, `G2`, `G3`):

```mermaid
flowchart LR
    subgraph D1["Ngày 1 (13–14/12)"]
        M0["M0–M1: Chốt DECISIONS,<br/>dựng env, tải ECQA & COPA"] --> M2["M2: Thay golden20 thật,<br/>chạy pass mock + test"]
    end
    M2 --> G1{{"Cổng G1<br/>14/12 tối"}}
    subgraph D2["Ngày 2–3 (15–16/12)"]
        G1 --> M3["M3: Cài generate_hint &<br/>fidelity thật, test Bảng 1/H18"]
        M3 --> M4["M4: Chạy Alg. 1 ECQA<br/>(50 → 500 mẫu) + vẽ đường cong"]
    end
    M4 --> G2{{"Cổng G2<br/>16/12 tối"}}
    subgraph D3["Ngày 4–5 (17–18/12)"]
        G2 --> M5["M5: Chạy COPA (Alg. 1)<br/>& 2 baseline SelfExp/CoT (3 seed)"]
        M5 --> M6["M6: Kiểm tra chất lượng gợi ý<br/>(100 mẫu NLI) + Truthfulness ECQA"]
    end
    M6 --> G3{{"Cổng G3<br/>18/12 tối"}}
    subgraph D4["Ngày 6 (19/12)"]
        G3 --> M8["Kiểm tra lại số liệu, RUNLOG,<br/>bàn giao gói kết quả tái hiện"]
    end
```

Bên kiểm chứng bắt đầu gắn cải tiến ngay sau **Cổng G1 (14/12)** nhờ bản mock trong `src/faithlm/mock.py` mà không phải chờ đến 19/12.

| Ngày | Mốc | Việc chính | Sản phẩm bàn giao | Tiêu chí hoàn thành |
| --- | --- | --- | --- | --- |
| **Ngày 1** (13–14/12) | **M0–M2** | Chốt `DECISIONS.md` & `explainer_model`; cập nhật GPU cục bộ (nếu chạy local); dựng env; nạp ECQA & COPA (kiểm tra sửa nhãn); thay 20 mẫu thật vào `data/golden20.jsonl`; chạy mô hình đích trên 20 mẫu | `DECISIONS.md` đã chốt, `golden20.jsonl` thật, `requirements.txt` khóa | In được 3 mẫu/bộ; độ chính xác COPA hợp lý; 16/16 test + mock pass; **Cổng G1** |
| **Ngày 2** (15/12) | **M3** | Cài `generate_hint` và `fidelity` thật (`flip`, và `prob_diff` nếu kịp); kiểm thử ví dụ Bảng 1 & Hình 18; **đo thời gian thực tế trên 20 mẫu vàng** để ước lượng cho 50/500 mẫu | `models/target.py`, `models/explainer.py`, `hints.py`, `fidelity.py` | Đúng hướng trên ví dụ bài (nếu không, ghi phân tích, không ép); chốt tốc độ chạy |
| **Ngày 3** (16/12) | **M4** | Chạy Thuật toán 1 trên ECQA: pilot 50 mẫu trước, kiểm tra log & parser đáp án, sau đó chạy tập chính (500 mẫu) và vẽ đường cong fidelity theo bước (Hình 3) | JSONL ECQA + biểu đồ đường cong + dòng `RUNLOG.md` | 50 mẫu không lỗi; đường cong ECQA hợp lý; **Cổng G2** |
| **Ngày 4** (17/12) | **M5a** | Chạy Thuật toán 1 trên Balanced COPA (500 mẫu) và cài + chạy 2 baseline **SelfExp**, **Self-consistency** trên cùng mẫu ECQA & COPA | `baselines/selfexp.py`, `selfconsistency.py`, JSONL baseline | Cùng schema JSONL 19 trường, cùng tập mẫu và seed |
| **Ngày 5** (18/12) | **M5b–M6** | Chạy đủ **3 seed** (trung bình ± độ lệch chuẩn); chạy kiểm tra **chất lượng gợi ý trái ngược** (§4.5, 100 mẫu, 2 mô hình NLI) và **truthfulness** trên ECQA (nếu kịp) | Bảng so sánh 3 seed + bảng tỉ lệ NLI gợi ý + truthfulness | Có đủ bảng đối chiếu xu hướng với paper; **Cổng G3** |
| **Ngày 6** (19/12) | **Bàn giao** | Rà soát toàn bộ kết quả & đối chiếu tiêu chí mục 10; kiểm tra mọi con số đều có dòng ở `RUNLOG.md`; viết tóm tắt kết quả tái hiện & dọn repo | Repo sạch, `RUNLOG.md` đầy đủ, bảng kết quả & ghi chú sai khác | Bên kiểm chứng tải về tái lập được ECQA từ `README.md` và đối chiếu khớp số liệu |

---

## 9. Mức ưu tiên trong sprint 6 ngày (13/12 → 19/12)

Hoàn thành hết nhóm **Bắt buộc** trước. Nếu thiếu thời gian trên Colab T4, **cắt từ dưới lên**, tuyệt đối không cắt baseline hay 3 seed.

| Mức | Hạng mục | Ghi chú cho sprint 6 ngày |
| --- | --- | --- |
| **Bắt buộc (phải xong trước 19/12)** | Thuật toán 1 trên **ECQA** và **Balanced COPA** (1 mô hình đích: Phi-2 hoặc Vicuna-7B 4-bit; 1 mô hình giải thích) | Đường chuẩn cốt lõi để bên kiểm chứng so sánh cải tiến |
| **Bắt buộc (phải xong trước 19/12)** | Hai baseline **SelfExp** và **Self-consistency**, chấm bằng cùng `fidelity()` | Không có baseline thì không kết luận được xu hướng |
| **Bắt buộc (phải xong trước 19/12)** | Kiểm tra **chất lượng gợi ý trái ngược** (§4.5) bằng NLI trên **100 mẫu** + đọc tay 20 mẫu vàng | Điểm yếu trực tiếp mà bên kiểm chứng sẽ cải tiến sau 19/12 |
| **Bắt buộc (phải xong trước 19/12)** | **3 seed** (`42, 43, 44`), báo cáo trung bình ± độ lệch chuẩn, ghi đủ `RUNLOG.md` | Đảm bảo độ tin cậy thống kê |
| **Nên làm (nếu dư thời gian ở Ngày 5)** | Đánh giá **truthfulness** trên ECQA (RoBERTa-Large NLI, XLNet-Large NLI + 1 LLM chấm) | Kết quả chính thứ hai của bài báo |
| **Nên làm (nếu dư thời gian)** | Chạy thêm `score_mode=prob_diff` song song với `flip` (hoặc mô hình đích thứ hai) | Làm rõ khác biệt lý thuyết (§3.1) vs mã gốc |
| **Ngoài phạm vi sprint 6 ngày** | TriviaQA-Long, Thuật toán 2, chuyển giao Social-IQA/XCOPA, MedMCQA, mô hình đích lớn (Bảng 7), khảo sát nhiệt độ/top-p | Tốn kém thời gian/GPU; chỉ cân nhắc sau 19/12 nếu nhóm còn dư thời gian trước 31/12 |

---

## 10. Tiêu chí tái hiện đạt

Tick vào từng mục khi hai người cùng đồng ý:

- [ ] Trên ECQA và COPA, FaithLM có độ trung thực cao hơn SelfExp và Self-consistency ở bước 20 (trung bình 3 seed).
- [ ] Đường cong theo bước đi lên và gần ổn định về cuối như Hình 3; nếu không, có phân tích nguyên nhân.
- [ ] Tỉ lệ gợi ý được hai mô hình NLI xếp vào nhóm nghĩa đối lập cùng bậc với bài (~80% trở lên); nếu thấp hơn, ghi rõ và phân tích.
- [ ] Truthfulness: tỉ lệ "giống" của FaithLM cao hơn hai baseline trên ECQA.
- [ ] Trên bộ 20 mẫu vàng, đọc tay thấy gợi ý thật sự phản bác lời giải thích.
- [ ] Mọi khác biệt so với bài và mã gốc đã ghi đầy đủ trong `DECISIONS.md`.
- [ ] Một người ngoài nhóm chạy lại được ECQA từ `README.md`.

Nếu xu hướng không tái hiện được, đó vẫn là kết quả khoa học có giá trị, miễn là đã kiểm chứng giả thuyết nguyên nhân (đổi explainer, prompt, `score_mode`, `stop_rule`) và báo cáo trung thực.

---

## 11. Rủi ro và cách xử lý

| Rủi ro | Dấu hiệu | Cách xử lý |
| --- | --- | --- |
| Mô hình giải thích gốc ngừng hoạt động (`claude-2`, Azure cũ) | Không gọi được hoặc số liệu lệch | Dùng mô hình hiện hành, ghi tên + phiên bản + ngày chạy, so xu hướng |
| Gợi ý trái ngược không thật sự mâu thuẫn | Tỉ lệ NLI đồng nghĩa/trung tính cao (Hình 18, trường hợp 3) | Ghi lại tỉ lệ trong lõi (đây là điểm bên kiểm chứng sẽ lọc bằng hook `hint_postprocess`) |
| Mô hình giải thích từ chối trả lời | Câu chứa `apologize` / `Unfortunately` | Ghi đếm số lần từ chối; không dùng biểu thức lỗi ưu tiên toán tử của mã gốc |
| Điểm $S_E$ luôn bằng 0 hoặc 1 | Đường cong phẳng | Kiểm tra parser tách đáp án; tránh fallback rò rỉ `gt` của mã gốc |
| Kết quả dao động mạnh giữa các lần chạy | Độ lệch chuẩn lớn giữa seed | Cố định seed, kiểm tra `do_sample` / `temperature`, chạy 3 seed |
| Hết GPU / ngân sách API | Chạy dở giữa chừng | Ưu tiên explainer cục bộ, chạy pilot 50 mẫu trước, lưu JSONL sau từng mẫu để resume |
| Lỗi nạp dataset (LongBench, `load_metric`) | `ImportError` / lỗi script dataset | Ghim `datasets>=2.18.0,<3.0.0`, không import `load_metric` |
| Trễ tiến độ ở M4 | Không kịp làm hết mục 9 | Cắt từ nhóm "Có thể làm" → "Nên làm"; **không bao giờ cắt** baseline hay 3 seed |

---

## 12. Ghi chép thí nghiệm

Hai tệp bắt buộc ở gốc repo (Bảo cập nhật, bên kiểm chứng theo dõi):

- [DECISIONS.md](../DECISIONS.md): ghi lựa chọn, lý do, ngày và người quyết định cho từng điểm lệch giữa bài và mã.
- [RUNLOG.md](../RUNLOG.md): mỗi lần chạy lớn một dòng (`Ngày`, `Run ID`, `Config hash`, `Mô hình`, `Mẫu`, `Seed`, `Kết quả chính`, `Ghi chú`). Một kết quả không có dòng trong `RUNLOG.md` sẽ không đưa vào báo cáo.

---

## 13. Checklist bàn giao cho bên kiểm chứng (hạn chót 19/12/2026)

- [ ] **Ngày 1 (13–14/12 — Cổng G1):** `DECISIONS.md` đã chốt, cập nhật GPU cục bộ (nếu chạy local) trong `AGENTS.md`, `data/golden20.jsonl` có 20 mẫu thật, mock & test pass.
- [ ] **Ngày 2 (15/12):** `generate_hint` và `fidelity` thật + kiểm thử ví dụ Bảng 1 & Hình 18 + ước lượng tốc độ từ 20 mẫu vàng.
- [ ] **Ngày 3 (16/12 — Cổng G2):** kết quả JSONL Thuật toán 1 trên ECQA (50 → 500 mẫu) và biểu đồ đường cong theo bước.
- [ ] **Ngày 4–5 (17–18/12 — Cổng G3):** kết quả COPA + 2 baseline SelfExp/Self-consistency (3 seed) + bảng kiểm tra chất lượng gợi ý (100 mẫu NLI) + truthfulness ECQA (nếu kịp).
- [ ] **Ngày 6 (19/12 — Bàn giao cuối sprint):** đối chiếu hoàn chỉnh tiêu chí mục 10, `RUNLOG.md` đầy đủ mọi dòng chạy, repo sạch để bên kiểm chứng tiếp nhận từ 20/12.

Báo ngay cho bên kiểm chứng nếu cần đổi chữ ký hàm/schema, gặp nghẽn tốc độ trên T4 cần điều chỉnh cỡ mẫu, hoặc trễ một cổng quá nửa ngày so với lịch.

---

## 14. Nguồn và lưu ý

### Nguồn đã kiểm chứng trực tiếp

- [FaithLM: Towards Faithful Explanations for Large Language Models — EACL 2026 PDF](https://aclanthology.org/2026.eacl-long.177.pdf) (tr. 3802–3824, DOI `10.18653/v1/2026.eacl-long.177`).
- [Mã nguồn chính thức `ynchuang/FaithLM`](https://github.com/ynchuang/FaithLM) — đã kiểm tra đầy đủ `main_local.py`, `main_global.py`, `model/predictor.py`, `model/explainer.py`, `README.md`.

### Nguồn tham khảo thêm (chưa mở chi tiết)

- [Bản arXiv v4 (`2402.04678v4`)](https://arxiv.org/abs/2402.04678v4): ghi repo là `ynchuang/xLLM`; dùng để đối chiếu nếu cần tìm ngữ cảnh thay đổi giữa các phiên bản bài.
- `lklong1551019/NLP_Final`: một đồ án của nhóm khác mô tả là bản refactor FaithLM kèm XCOPA tiếng Việt. **Quy tắc học thuật:** tuyệt đối không sao chép mã hay kết quả; bên kiểm chứng lưu ý để tránh trùng hướng nếu định làm XCOPA tiếng Việt.
