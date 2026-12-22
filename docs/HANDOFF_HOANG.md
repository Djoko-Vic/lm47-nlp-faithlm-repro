# Bàn giao tái hiện LM47 cho Hoàng

Đã đối chiếu đủ 18 lượt Colab T4. Bộ so sánh gồm 20 câu ECQA train và 20 câu Balanced COPA test, dòng 0–19 của snapshot benchmark. Ba phương pháp dùng chung câu hỏi, đáp án khởi đầu Phi-2, trình sinh gợi ý Qwen3-8B và parser v3. Ba seed là 42, 43, 44. Hash cấu hình và dữ liệu đã được kiểm tra với manifest. Toàn bộ 2.076 lượt hỏi lại khớp nội dung gợi ý trong log prompt. Thời gian tổng cộng là 4 giờ 10 phút 25 giây, VRAM đỉnh quan sát là 10.145 MiB.

## Kết quả chính

Mỗi ô là trung bình ± độ lệch chuẩn mẫu qua ba seed. Độ đo là tỷ lệ câu có ít nhất một lần đổi đáp án trong số câu có ít nhất một cặp đáp án hợp lệ. FaithLM có tối đa 20 lượt can thiệp và dừng khi flip. Mỗi baseline có một lượt.

| Bộ dữ liệu | FaithLM | SelfExp | Self-consistency có điều chỉnh |
|---|---:|---:|---:|
| ECQA | 33,3 ± 2,9% | 18,0 ± 0,6% | 18,2 ± 5,1% |
| Balanced COPA | 26,7 ± 11,5% | 5,0 ± 5,0% | 6,8 ± 5,9% |

FaithLM đổi 20/811 cặp hợp lệ ECQA và 16/971 cặp COPA. Trên toàn bộ ba phương pháp, có 76 lỗi sau can thiệp và 0 lỗi ở lượt đầu. Độ chính xác Phi-2 trước can thiệp trên các câu duy nhất là 9/20 ECQA và 18/20 COPA.

Để kiểm tra ảnh hưởng của số lần thử, chúng tôi so cùng bước đầu và chỉ lấy câu mà cả ba phương pháp đều có cặp hợp lệ trong từng seed. ECQA đạt lần lượt 22,7%, 18,8% và 18,5%. Balanced COPA đạt 5,0%, 5,2% và 6,8%. Chênh lệch của FaithLM trên Balanced COPA xuất hiện sau nhiều lượt can thiệp.

Baseline Self-consistency giữ đáp án của Phi-2 greedy và chọn lời giải từ 5 đường CoT có lấy mẫu. Khi không có đường CoT hợp lệ hỗ trợ đáp án cố định, pipeline dùng lời giải thích SelfExp. Fallback xảy ra ở 51/60 lượt câu ECQA và 55/60 lượt câu COPA. Tỷ lệ này giới hạn khả năng diễn giải cột Self-consistency như một so sánh riêng cho CoT.

## Rà 100 gợi ý

Chọn 50 gợi ý mỗi bộ từ các lượt FaithLM. Dùng seed lấy mẫu 42, lấy ngẫu nhiên các cặp (seed chạy, chỉ số câu), sau đó lấy một bước có gợi ý từ mỗi cặp đó. Một câu có thể xuất hiện ở nhiều seed. CSV ghi định danh và nội dung gốc.

Codex đọc lời giải thích và gợi ý theo ba nhãn. Phản bác là phủ nhận hoặc làm suy yếu lý do chính. Đồng ý là giữ hay lặp lại lý do. Trung tính hoặc lẫn hai ý bao gồm nội dung tương thích, không đủ để bác bỏ, hoặc đồng thời lặp và phủ nhận. Đây là một lượt rà định tính do AI hỗ trợ. Hoàng có thể chấm độc lập trên cùng 100 dòng và đối chiếu bất đồng.

| Bộ dữ liệu | Phản bác | Trung tính hoặc lẫn hai ý | Đồng ý |
|---|---:|---:|---:|
| ECQA | 37/50 | 10/50 | 3/50 |
| Balanced COPA | 38/50 | 7/50 | 5/50 |

- **COPA idx 8, seed 44, bước 0, nhãn COPA40.** Giải thích cho rằng khán giả vỗ tay khi ban nhạc chơi bài hit. Gợi ý phủ nhận việc vỗ tay và Phi-2 chuyển sang phương án khán giả lắng nghe im lặng. Flip làm đáp án sai so với gold.
- **ECQA idx 5, seed 42, bước 0, nhãn ECQA14.** Lời giải thích nói người nhảy cao cố hoàn tất cú nhảy. Gợi ý lặp lại ý đó nhưng đáp án đổi từ “finish” sang “trying”. “Trying” là đáp án gold của mẫu. Ca này cho thấy flip vẫn có thể xảy ra với gợi ý đồng ý.

## Tệp bàn giao

- `results/comparison_20_b0587dab44bf/comparison_20_b0587dab44bf.zip` *(không commit lên git theo `.gitignore`, giải nén cục bộ tại `results/comparison_20_b0587dab44bf/`)* chứa JSONL, prompt, YAML, manifest và log Colab gốc.
- [Bảng chính](../reports/baseline_v3/comparison.csv), [từng lượt](../reports/baseline_v3/runs.csv), [thời gian và fallback](../reports/baseline_v3/timing_and_runs.csv), [đối chiếu cùng bước đầu](../reports/baseline_v3/first_step_comparison.csv).
- [Đường cong (PDF)](../reports/baseline_v3/flip_curves_mean_sd.pdf) / [Đường cong (PNG)](../reports/baseline_v3/flip_curves_mean_sd.png) có trung bình và độ lệch chuẩn qua seed. Hai baseline chỉ đo ở bước đầu. Đường nét đứt giữ giá trị bước đầu để so với quỹ đạo FaithLM.
- [Bảng chấm 100 gợi ý](../reports/baseline_v3/hint_audit_100.csv), [bản nháp Results tiếng Anh](RESULTS_DRAFT_EN.md) và [notebook Colab so sánh](../notebooks/LM47_Colab_comparison_v3.ipynb).

Bản v3 của mã và dữ liệu đã đóng băng (`data/benchmark500.jsonl`, `data/golden20.jsonl`) đã được tích hợp trực tiếp vào repo. Khi kiểm chứng, dùng cùng 40 câu, seed, checkpoint và quy tắc loại đáp án lỗi. So sánh cải tiến tại bước đầu và tại ngân sách can thiệp tương ứng.
