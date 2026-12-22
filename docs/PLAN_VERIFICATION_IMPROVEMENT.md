# Kế hoạch chi tiết giai đoạn Kiểm chứng & Cải tiến (22/12 → 31/12/2026)

**Người phụ trách:** Hoàng (Bên kiểm chứng và cải tiến)  
**Cơ sở đầu vào:** Gói bàn giao tái hiện v3 của Gia Bảo (commit `6f889df`, [HANDOFF_HOANG.md](HANDOFF_HOANG.md), [RESULTS_DRAFT_EN.md](RESULTS_DRAFT_EN.md), log thô tại `results/comparison_20_b0587dab44bf/`) và quy định môn học (`LM-code_requirements.pdf`).  
**Môi trường chạy của Hoàng:** Google Colab **A100** (40/80 GB VRAM).  
**Hạn nộp đồ án:** `31/12/2026` (còn 9 ngày).  
**Trạng thái:** `v3 — ĐÃ CHỐT (22/12/2026)`

---

## 1. Tóm tắt hiện trạng sau bàn giao của Gia Bảo

Đường chuẩn (baseline) đã được đối chiếu độc lập từ 18 tệp JSONL gốc và khớp 100% với bảng báo cáo (`SHA256SUMS` 15/15 OK, 22/22 unit test pass):

- **Thiết lập cố định của đường chuẩn:** 20 câu đầu ECQA `train` + 20 câu đầu Balanced COPA `test` (`data/benchmark500.jsonl`, `idx 0..19`), 3 seed (`42, 43, 44`), target `microsoft/phi-2` (NF4, greedy `temp=0.0`, parser v3), explainer & hint `Qwen/Qwen3-8B` (NF4, `enable_thinking=False`, `temp=0.9`, `top_p=0.9`), `score_mode=flip`, `stop_rule=paper`.
- **Kết quả đường chuẩn (tỷ lệ câu flip ở ngân sách đầy đủ — Alg.1 20 bước vs. baseline 1 bước):**
  - ECQA: FaithLM **`33,3 ± 2,9%`** | SelfExp **`18,0 ± 0,6%`** | Self-consistency **`18,2 ± 5,1%`**
  - Balanced COPA: FaithLM **`26,7 ± 11,5%`** | SelfExp **`5,0 ± 5,0%`** | Self-consistency **`6,8 ± 5,9%`**
- **Ngân sách phần cứng thực tế đã đo trên Colab T4 (16 GB):**
  - VRAM đỉnh: **`10.145 MiB`** (~10,1 GB) khi nạp đồng thời Phi-2 + Qwen3-8B NF4 → còn dư **~5,5 GB VRAM** trên T4 (đủ nạp thêm một mô hình NLI cỡ 0,4–1,4 GB).
  - Thời gian chạy 1 lượt Alg.1 (20 câu, tối đa 20 bước): ~30 phút (~3 giờ cho 6 lượt Alg.1 trên cả 2 bộ × 3 seed); 1 lượt baseline: ~4–6 phút.

### Năm điểm yếu / lỗ hổng đã nhận diện trực tiếp từ dữ liệu và mã v3

| # | Phát hiện đã xác minh | Bằng chứng từ gói v3 | Ý nghĩa khoa học cho báo cáo |
| --- | --- | --- | --- |
| **W1** | **~25% gợi ý trái ngược không thật sự phản bác và gây flip giả** | `hint_audit_100.csv`: ECQA chỉ `37/50` (`74%`) `contradiction`, COPA `38/50` (`76%`). **3/11 ca flip** ECQA trong tập audit đến từ gợi ý `agreement` (`ECQA14`) hoặc `neutral_or_mixed`. Nhiều mẫu (`ECQA15`, `ECQA22`) bị Qwen3 lặp lại lời giải thích trước dòng `Contrary hint:`. | Gợi ý hỏng làm phồng giả điểm trung thực $S_E$; là đích cải tiến trực tiếp số 1 (`use_hint_filter: true`). |
| **W2** | **Lợi thế của FaithLM phụ thuộc mạnh vào số lượt thử (20 bước vs. 1 bước)** | `first_step_comparison.csv`: ở cùng bước 0, ECQA là `22,7%` vs `18,8%` vs `18,5%`; COPA FaithLM chỉ **`5,0%`**, thấp hơn SelfExp (`5,2%`) và Self-consistency (`6,8%`). | Cần đối chứng bằng **placebo/shuffled hint** và phân tích hiệu ứng thử nhiều lần (multiple-testing) + tính vòng tròn. |
| **W3** | **Self-consistency fallback về SelfExp tới `106/120` lượt (`88,3%`)** | `src/faithlm/baselines/selfconsistency.py:29` dùng `re.fullmatch(...)` quá chặt với output của Phi-2 (vốn hay sinh thêm nội dung/tiêu đề sau `Answer: X`). | Cần kiểm chứng nguyên nhân trên log prompt/console gốc để phân tích trung thực (và thử đánh giá bản parser CoT nới lỏng nếu cần). |
| **W4** | **Thiếu đánh giá NLI tự động (§4.5) và Truthfulness trên ECQA (§4.3)** | Bảng 100 gợi ý mới do Codex chấm định tính; chưa chạy 2 mô hình NLI chuẩn của bài (RoBERTa-Large, XLNet-Large) và chưa đối chiếu giải thích với human rationale `q_exp` của ECQA. | Chạy được trực tiếp trên 18 tệp JSONL đã có của Bảo, tốn rất ít GPU nhưng lấp đủ 2 trục đánh giá cốt lõi của bài báo. |
| **W5** | **Điểm `flip` nhị phân rời rạc & gây 76 lượt lỗi sau can thiệp** | `flip` trên 20 câu nhảy từng nấc `5%` (độ lệch chuẩn COPA tới `±11,5%`); `TargetModel.predict` có 76 lượt `InvalidPrediction` sau khi chèn gợi ý; `TargetModel.answer_probabilities()` đang bỏ trống. | Bổ sung `score_mode=prob_diff` (1 forward pass softmax trên token A–E): không bao giờ lỗi parser, tín hiệu liên tục đúng §3.1, hỗ trợ trực tiếp quỹ đạo tối ưu. |

---

## 2. Mục tiêu, Bảo đảm tính khách quan trên A100 & Ràng buộc đề bài

### 2.1. Bảo đảm 100% tính khách quan khi Hoàng chạy Colab A100 (khác T4 của Bảo)
- **Vì sao cần kiểm soát khác biệt GPU?** A100 (Ampere `sm_80`) mặc định bật **TF32** (`allow_tf32=True`) còn T4 (Turing `sm_75`) không có TF32; sai số dấu phẩy động rất nhỏ giữa hai kiến trúc CUDA đôi khi có thể làm đổi 1 token ở biên và lan truyền qua 20 bước.
- **Quy trình đảm bảo khách quan tuyệt đối:**
  1. Giữ nguyên 100% checkpoint (`Phi-2 810d367`, `Qwen3-8B b968826`), lượng tử hóa NF4 (`fp32` compute cho Phi-2, `fp16` compute cho Qwen3-8B), seed (`42, 43, 44`), parser v3 và 40 câu đóng băng (`data/benchmark500.jsonl`, `idx 0..19`).
  2. Tắt TF32 (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`) để bám sát FP32 của T4.
  3. **Chạy lại 6 lượt baseline FaithLM gốc (20 ECQA + 20 COPA × 3 seed) trên chính A100** (~35–45 phút tổng cộng trên A100):
     - **Kiểm chứng chéo (cross-GPU reproducibility):** đối chiếu trực tiếp kết quả T4 của Bảo với A100 của Hoàng.
     - **So sánh cùng phần cứng:** mọi đối chiếu **Baseline vs. Cải tiến B1 vs. Cải tiến B2** đều nằm trên cùng A100 (công bằng cả về điểm số lẫn thời gian chạy).

### 2.2. Nguyên tắc triển khai
1. **Giữ nguyên hợp đồng giao diện:** Mọi cải tiến bật/tắt bằng cờ YAML (`use_hint_filter`, `score_mode`) mà không phá chữ ký hàm hay schema JSONL 19 trường.
2. **So sánh song song 2 mức:** luôn báo cáo đồng thời **bước đầu (step 0)** và **ngân sách đầy đủ (20 bước)** theo [HANDOFF_HOANG.md](HANDOFF_HOANG.md).
3. **Truy xuất 100% về `RUNLOG.md`:** mọi lượt chạy mới đều lưu JSONL + `*.prompts.jsonl` + ghi vào [RUNLOG.md](../RUNLOG.md) và [DECISIONS.md](../DECISIONS.md).

### 2.3. Đối chiếu yêu cầu báo cáo (`LM-code_requirements.pdf`)
- **Cảnh báo quan trọng về định dạng & ngôn ngữ (Mục III.1, tr. 6–7):**
  - Tài liệu `LM-code_requirements.pdf` quy định rõ: **template ACL Short Paper** (`acl-org/acl-style-files`), **tối đa 4 trang nội dung chính** (không tính References và Appendix), **không tự ý sửa font/cỡ chữ/margin**, và **báo cáo viết bằng tiếng Anh**.
  - Nếu bạn dự định dùng **Typst viết bằng tiếng Việt**, cần kiểm tra lại với giảng viên xem có được phép viết tiếng Việt và dùng bản mô phỏng ACL bằng Typst hay bắt buộc nộp đúng template LaTeX ACL bằng tiếng Anh.
- **Cấu trúc 9 mục bắt buộc (Mục III.2, tr. 7–8):** Abstract → 1. Introduction → 2. Problem Description / Background (kèm ví dụ & sơ đồ độc lập) → 3. Related Work → 4. Method → 5. Experimental Setup → 6. Results and Analysis (định lượng + định tính/error analysis) → 7. Conclusion & Future Work → **8. Summarization of the proposed method** → **9. Data, source code and notebook (nén upload Google Drive kèm link)**.
- **Điểm cộng dữ liệu tiếng Việt (Mục I.2 & III.2):** Có thể cân nhắc thêm một thí nghiệm ngắn trên **20 câu XCOPA tiếng Việt (`vi`)** (đã có sẵn `format_xcopa_records(..., lang="vi")` trong `src/faithlm/data.py`, chạy trên A100 chỉ mất ~15–20 phút) để lấy điểm cộng nếu còn dư thời gian!

---

## 3. Thiết kế chi tiết các hạng mục thực hiện

### Phần A — Kiểm chứng sâu trên dữ liệu có sẵn (Ưu tiên 1, ~30–45 phút GPU T4)

Không cần chạy lại Thuật toán 1; chạy trực tiếp trên 18 tệp JSONL đã giải nén tại `results/comparison_20_b0587dab44bf/raw/` và `reports/baseline_v3/hint_audit_100.csv`.

#### A1. Kiểm chứng chất lượng gợi ý bằng 2 mô hình NLI chuẩn (§4.5) & Chấm tay độc lập
- **Mục tiêu:** Thay vì chỉ có 1 nguồn chấm định tính (Codex), đánh giá khách quan bằng đúng 2 mô hình NLI trong bài báo (Nie et al., 2020) cộng nhãn độc lập của Hoàng:
  - `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli`
  - `ynie/xlnet-large-cased-snli_mnli_fever_anli_R1_R2_R3-nli`
- **Triển khai:** Hoàn thiện `src/faithlm/eval/hint_quality.py` và script `scripts/eval_hint_quality.py`.
- **Phạm vi chạy:**
  1. Trên **100 dòng `hint_audit_100.csv`**: tính phân bố `contradiction / neutral / entailment`, ma trận nhầm lẫn và **Cohen's $\kappa$** giữa RoBERTa-NLI, XLNet-NLI, Codex và nhãn chấm tay của Hoàng (đặc biệt kiểm tra lại toàn bộ ca bất đồng).
  2. Trên **toàn bộ 1.782 cặp hợp lệ** của 6 lượt FaithLM (`811` ECQA + `971` COPA): đo **tỷ lệ flip có điều kiện** $P(\text{flip} \mid \text{contradiction})$ so với $P(\text{flip} \mid \text{non-contradiction})$ để chứng minh định lượng hiện tượng **false flip**.
- **Đầu ra:** `reports/verification/hint_nli_100.csv`, `reports/verification/hint_nli_all_pairs.csv`, bảng Cohen's $\kappa$ & tỷ lệ false flip.

#### A2. Đánh giá Truthfulness trên ECQA (§4.3, Hình 4)
- **Mục tiêu:** Bổ sung trục đánh giá chính thứ hai của bài báo (hiện phần tái hiện chưa có) bằng cách so sánh lời giải thích sinh ra với giải thích chuẩn của con người trong ECQA (`taskA_pos` / `q_exp`).
- **Triển khai:** Hoàn thiện `src/faithlm/eval/truthfulness.py` và `scripts/eval_truthfulness.py`.
  - Lấy giải thích chuẩn của con người cho đúng 20 câu đầu ECQA `train` (khớp exact text với `data/benchmark500.jsonl`, lưu đóng băng vào `data/ecqa20_human_rationale.jsonl` kèm SHA-256).
  - Chấm cho 3 phương pháp (`FaithLM` bước cuối/tốt nhất, `SelfExp`, `Self-consistency`) trên cả 3 seed bằng **3 bộ chấm**:
    1. `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli` (nhãn `entailment` = similar, `contradiction` = dissimilar, `neutral` = non-relevant)
    2. `ynie/xlnet-large-cased-snli_mnli_fever_anli_R1_R2_R3-nli`
    3. LLM judge cục bộ (`Qwen/Qwen3-8B`, `enable_thinking=False`, greedy `temp=0.0`) dùng prompt Bảng 9 **đã sửa lỗi trùng nhãn D13**: `(G-1) similar/relevant contents`, `(G-2) dissimilar/opposite contents`, `(G-3) non-relevant contents`.
- **Đầu ra:** `reports/verification/ecqa_truthfulness.csv` và biểu đồ cột so sánh 3 phương pháp (tương tự Hình 4).

#### A3. Thí nghiệm kiểm soát 1 — Placebo / Shuffled Hint (Đo nhiễu flip nền)
- **Mục tiêu:** Trả lời trực tiếp câu hỏi phản biện: *"Khi chèn một gợi ý trái ngược hoàn toàn không liên quan (lấy từ câu hỏi khác), Phi-2 có tự đảo đáp án do nhiễu prompt không?"*
- **Thiết lập:** Trên đúng 40 câu × 3 seed và cùng số cặp can thiệp từ log FaithLM của Bảo, thay `hint` của câu `idx` bằng `hint` của câu `(idx + 1) % 20` (cùng dataset, cùng độ dài phân bố), chỉ chạy lại `TargetModel.predict()` của Phi-2 (không cần Qwen3 → chạy toàn bộ mất **< 5 phút trên T4**!).
- **Đầu ra:** So sánh tỷ lệ flip của **FaithLM thật** vs. **Placebo/Shuffled Hint** (tại bước 0 và 20 bước) trong `reports/verification/placebo_control.csv`. Nếu Placebo cũng có flip đáng kể, đó là bằng chứng sắc bén về tính dễ nhiễu (prompt sensitivity) của phép đo $S_E$ khi dùng `flip` nhị phân trên Phi-2!

#### A4. Kiểm tra hồi cứu `prob_diff` trên 18 lượt của Bảo + Phân tích lỗi fallback Self-consistency
- **Mục tiêu 1 (`prob_diff` hồi cứu):** Cài `TargetModel.answer_probabilities()` (1 forward pass softmax trên các token lựa chọn `A..E`, không lỗi `InvalidPrediction`) rồi chấm lại toàn bộ 18 lượt đã chạy của Bảo (< 5 phút trên T4). Kiểm tra:
  - Phân bố $\Delta P = P(y \mid X) - P(y \mid X, \neg E)$ của 3 phương pháp (liệu `prob_diff` có giảm độ lệch chuẩn `±11,5%` của `flip` và cho thấy FaithLM > SelfExp ngay từ bước 0 không?).
  - Tương quan giữa $\Delta P$ và nhãn NLI `contradiction` vs. `non-contradiction`.
- **Mục tiêu 2 (Self-consistency fallback):** Quét log `console.log` / `*.prompts.jsonl` trong `results/comparison_20_b0587dab44bf/` để phân loại chính xác nguyên nhân 106/120 lượt fallback (do `re.fullmatch` bỏ sót hậu tố sau `Answer: X` hay do Phi-2 không sinh ra dòng `Answer:`).

---

### Phần B — Hai cải tiến có mục tiêu (Ưu tiên 2, gắn sạch qua cấu hình YAML)

#### B1. Cải tiến 1 (Bắt buộc — Trọng tâm chính): Bộ lọc & Sinh lại gợi ý dẫn đường bằng NLI (`use_hint_filter: true`)

- **Động lực:** Khắc phục trực tiếp điểm yếu **W1** (~25% gợi ý không phản bác, lỗi lặp lời giải thích `ECQA15`/`ECQA22`, và 27,3% flip giả trên ECQA audit).
- **Vị trí cài đặt:** `src/faithlm/improvements/hint_filter.py` — kích hoạt hoàn toàn qua hook `hint_postprocess(explanation, hint, cfg)` khi `use_hint_filter: true` (không phá chữ ký hàm hay schema JSONL 19 trường).
- **Cơ chế 2 tầng:**
  1. **Tầng 1 — Làm sạch định dạng (0 chi phí GPU):**
     - Nếu `hint` chứa dòng `Contrary hint:` (lỗi `ECQA15`/`ECQA22`), tách lấy phần sau nhãn đó.
     - Nếu `hint` lặp nguyên văn `explanation` ở phần đầu, cắt bỏ phần lặp.
     - Chuẩn hóa xuống 1 câu gọn, loại bỏ trường hợp rỗng.
  2. **Tầng 2 — Xác minh NLI & Sinh lại có phản hồi (NLI-Guided Rejection Sampling):**
     - **Mô hình NLI đã chọn:** **`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`** (~435M tham số, ~0,9 GB VRAM ở FP16, ~68k lượt tải/tháng trên Hugging Face — vượt `tasksource/ModernBERT-large-nli` +15–17 điểm trên ANLI R2/R3 và +7,3 điểm trên WANLI; đồng thời **hoàn toàn độc lập** với 2 mô hình đánh giá `RoBERTa-Large` và `XLNet-Large` ở A1).
     - Tính xác suất mâu thuẫn $p_{\text{contra}} = P_{\text{NLI}}(\text{contradiction} \mid \text{premise}=E, \text{hypothesis}=\neg E)$.
     - Nếu $p_{\text{contra}} \ge \tau$ (mặc định $\tau = 0.70$, kiểm định ngưỡng trên 100 mẫu audit trước khi chốt): chấp nhận ngay.
     - Nếu $p_{\text{contra}} < \tau$: gọi lại Qwen3-8B tối đa $K = 3$ lần với seed retry xác định và prompt sửa lỗi tường minh (*"The candidate hint was judged as `<label>` rather than contradicting the explanation. Write ONE concise sentence that directly negates the core causal claim without repeating the explanation."*).
     - Nếu cả $K$ lần vẫn dưới $\tau$: chọn ứng viên có $p_{\text{contra}}$ cao nhất và ghi cờ `hint_filter_passed=false` vào tệp sidecar `*.hint_filter.jsonl` để phân tích.
- **Chống rò rỉ đánh giá (anti-circularity):** Bộ lọc dùng `DeBERTa-v3-large`, còn đánh giá chất lượng gợi ý đầu ra dùng 2 mô hình **độc lập** của bài (`RoBERTa-Large NLI` và `XLNet-Large NLI`) + rà mẫu bằng tay.
- **Thiết lập thí nghiệm so sánh:**
  - Chạy `configs/ecqa_hint_filter.yaml` và `configs/copa_hint_filter.yaml` (`use_hint_filter: true`) trên đúng **20 ECQA + 20 COPA × 3 seed (`42, 43, 44`)** trên Colab A100 (~45–60 phút tổng cộng cho cả 6 lượt).
- **Kỳ vọng & cách báo cáo trung thực:**
  - **Kỳ vọng chắc chắn:** Tỷ lệ gợi ý đạt `contradiction` tăng mạnh (từ ~74–76% lên **>90–95%**), xóa bỏ lỗi lặp nguyên văn và giảm mạnh **false flip**.
  - **Cần quan sát trung thực:** Tỷ lệ flip tổng thể có thể tăng (do gợi ý đánh đúng trọng tâm hơn) **hoặc** giảm nhẹ ở các ca trước đây bị flip giả (`ECQA14`) — báo cáo cả **flip rate tổng** lẫn **effective faithful flip rate** (tỷ lệ câu flip *kèm gợi ý thật sự mâu thuẫn*).

#### B2. Cải tiến 2 (Bắt buộc): Vòng lặp tối ưu dẫn đường bằng `score_mode=prob_diff` (Continuous Fidelity Optimization)

*(Đã loại bỏ phương án B2-b `separate_hint_model` theo quyết định của Hoàng để tập trung tối đa chất lượng cho B1 và B2.)*

- **Ý tưởng:** Trong Thuật toán 1 hiện tại (`score_mode=flip`), mọi bước không đảo đáp án đều nhận `score = 0.0` (tín hiệu phẳng — Qwen3-8B mù thông tin, không biết giải thích nào đang "gần" làm Phi-2 lung lay hơn). Khi dùng `prob_diff`:
  - Hoàn thiện `TargetModel.answer_probabilities()` (1 forward pass lấy softmax trên các token lựa chọn `A..E`).
  - Quỹ đạo `history` gửi cho Qwen3-8B mang điểm liên tục $S_E = P(y \mid X) - P(y \mid X, \neg E) \in [-1, 1]$ (đúng tinh thần §3.1 của bài báo).
  - Loại bỏ hoàn toàn **76 lượt `InvalidPrediction`** của Phi-2 sau can thiệp.
  - Đánh giá song song cả **flip rate** (`argmax P(·|X, ¬E) != y`), **mean $\Delta P$**, và **độ lệch chuẩn qua 3 seed** so với đường chuẩn `flip`.
- **Chi phí trên A100:** ~30–40 phút cho đủ 20 ECQA + 20 COPA × 3 seed (nhanh hơn `flip` vì Phi-2 chỉ cần 1 forward pass thay vì `generate(4)`).
- *(Tùy chọn mở rộng điểm cộng nếu còn dư thời gian sau B2)*: Chạy một thí nghiệm ngắn trên **20 câu XCOPA tiếng Việt (`vi`)** (Baseline vs. B1 `hint_filter`) để đáp ứng mục khuyến khích dữ liệu tiếng Việt của `LM-code_requirements.pdf`.

---

## 4. Lịch trình 9 ngày trên Colab A100 (22/12 → 31/12/2026)

```mermaid
flowchart LR
    D1["22–23/12<br/>Chốt kế hoạch,<br/>code Phần A + A100 anchor"] --> D2["23–24/12<br/>Chạy A1–A4 +<br/>6 lượt baseline trên A100 (~1 giờ)"]
    D2 --> D3["24–26/12<br/>Code & chạy B1<br/>DeBERTa-v3-large hint_filter (~1 giờ)"]
    D3 --> D4["26–27/12<br/>Code & chạy B2<br/>prob_diff Alg.1 (~40 phút)<br/>+ tùy chọn XCOPA-vi"]
    D4 --> D5["28–30/12<br/>Tổng hợp bảng/hình,<br/>viết báo cáo ACL 4 trang + slide"]
    D5 --> D6["30–31/12<br/>Rà soát tái lập, nén Drive,<br/>nộp bài 31/12"]
```

| Thời gian | Mốc | Công việc cụ thể | Sản phẩm bàn giao |
| --- | --- | --- | --- |
| **22–23/12** | **V0** | Chốt kế hoạch & ngôn ngữ báo cáo (xác nhận ACL tiếng Anh vs. tiếng Việt); rà `hint_audit_100.csv` & phân tích log fallback Self-consistency | Kế hoạch chốt; mã Phần A sẵn sàng chạy |
| **23–24/12** | **V1** | Chạy trên A100: **A1** (RoBERTa-Large + XLNet-Large NLI trên 100 & 1.782 cặp), **A2** (Truthfulness ECQA 3 bộ chấm), **A3** (Placebo/Shuffled Hint), **A4** (`prob_diff` hồi cứu), **và chạy đối chiếu 6 lượt baseline gốc trên A100** (tắt TF32) | `reports/verification/*`, bảng đối chiếu T4 vs A100 + cập nhật `RUNLOG.md` |
| **24–26/12** | **I1** | Cài & unit-test **B1** (`hint_filter.py` với `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` + retry); chạy đủ **20 ECQA + 20 COPA × 3 seed** trên A100; đánh giá lại bằng RoBERTa/XLNet NLI độc lập | JSONL & bảng so sánh Trước/Sau `hint_filter` (step 0, 20 bước, effective faithful flip rate) |
| **26–27/12** | **I2** | Cài & chạy **B2** (`score_mode=prob_diff` trong Alg. 1 trên 40 câu × 3 seed trên A100) *(+ tùy chọn 20 câu XCOPA-vi lấy điểm cộng tiếng Việt)* | JSONL & biểu đồ so sánh `flip` vs `prob_diff` (0 lỗi parser, hội tụ theo bước) |
| **28–30/12** | **R1** | Tổng hợp bảng/hình chuẩn ACL 2 cột; viết báo cáo 4 trang chính + Appendix (đủ 9 mục theo `LM-code_requirements.pdf`) & slide | Bản thảo báo cáo PDF + slide |
| **30–31/12** | **R2** | Đối chiếu 100% số liệu với `RUNLOG.md`, kiểm tra unit test, nén mã nguồn + dữ liệu + notebook lên Google Drive (Mục 9 báo cáo) và nộp bài **31/12/2026** | Repo sạch, link Drive, PDF báo cáo hoàn chỉnh |

---

## 5. Cấu trúc bảng kết quả dự kiến cho báo cáo cuối (4 trang chính + Appendix)

1. **Bảng 1 — Tái hiện đường chuẩn & đối chiếu phần cứng (40 câu × 3 seed):** FaithLM vs. SelfExp vs. Self-consistency (step 0 & 20 bước, ECQA & COPA, kèm đối chiếu T4 vs A100).
2. **Bảng 2 — Kiểm chứng độ tin cậy phép đo (Phần A):**
   - NLI trên 100 gợi ý & 1.782 cặp (RoBERTa-Large, XLNet-Large, Codex, Hoàng + Cohen's $\kappa$).
   - **False-flip & Placebo control:** $P(\text{flip} \mid \text{contradiction})$ vs. $P(\text{flip} \mid \text{non-contradiction})$ vs. **Shuffled Hint flip rate**.
   - **Truthfulness trên ECQA** (3 bộ chấm: RoBERTa-NLI, XLNet-NLI, Qwen3-8B judge).
3. **Bảng 3 — Hiệu quả Cải tiến 1 (`use_hint_filter: true`) & Cải tiến 2 (`score_mode=prob_diff`):** So sánh trực tiếp trên cùng A100: % `contradiction` NLI độc lập, Flip rate tổng, **Effective Faithful Flip Rate**, Mean $\Delta P$, SD qua 3 seed, và số lỗi `InvalidPrediction` (76 → 0).
4. *(Appendix)* Ví dụ định tính (error analysis `ECQA14`, `ECQA15`, `COPA40` trước/sau lọc), nguyên nhân fallback Self-consistency, prompt đầy đủ và bảng chi tiết theo từng seed.

---

## 6. Quyết định đã chốt (22/12/2026)

- **Định dạng & ngôn ngữ báo cáo cuối:** **Tiếng Anh**, chuẩn **ACL Short Paper** (`acl-org/acl-style-files`, tối đa 4 trang nội dung chính + References + Appendix, đủ 9 mục bắt buộc theo `LM-code_requirements.pdf`, bao gồm Mục 8 *Summarization of the proposed method* và Mục 9 *Data, source code and notebook* kèm link Google Drive).
- **Mở rộng điểm cộng tiếng Việt:** Có chạy thêm **20 câu XCOPA tiếng Việt (`vi`)** ở nhánh thí nghiệm bổ sung trên A100 (`Qwen/Qwen3-4B` làm target với `enable_thinking=False` + `Qwen/Qwen3-8B` làm explainer viết giải thích/gợi ý tiếng Anh cho tiền đề tiếng Việt để bộ chấm NLI tiếng Anh áp dụng thống nhất, khớp giao thức XCOPA-it của bài gốc).
- **Mô hình NLI trong bộ lọc B1:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (~0,9 GB VRAM FP16; độc lập hoàn toàn với `RoBERTa-Large` & `XLNet-Large` dùng khi đánh giá A1).
- **Phần cứng & tính khách quan:** Google Colab **A100** với `disable_tf32: true` (`allow_tf32 = False`) + chạy lại **6 lượt baseline FaithLM gốc** trên chính A100 để đối chiếu chéo với kết quả T4 của Gia Bảo.
- **Loại bỏ B2-b (`separate_hint_model`):** Tập trung tối đa chất lượng cho **Phần A (A1–A4)**, **B1 (`use_hint_filter`)**, **B2 (`score_mode=prob_diff`)**, **Combined (B1+B2)** và **XCOPA-vi**.
