# RUNLOG.md

Nhật ký chính thức cho mọi lần chạy thí nghiệm lớn.

**Quy tắc:** Một lần chạy không có dòng ghi nhận ở đây coi như chưa chạy — mọi con số trong báo cáo phải truy xuất được về đúng `Run ID`, `Config hash`, tên/phiên bản mô hình và `Seed`.

| Ngày | Run ID | Cấu hình (hash) | Mô hình đích, giải thích, gợi ý | Bộ dữ liệu & mẫu | Seed | Kết quả chính | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16/12/2026 | `20261216_alg1_ecqa_seed42_907513` | `907513ee4146` | Phi-2 `810d367`, Qwen3 chưa được gọi | ECQA train, idx 0–1 | 42 | 0 cặp hợp lệ, 2 lỗi trước can thiệp | T4, 98,65 s, đỉnh quan sát 5.541 MiB. |
| 16/12/2026 | `20261216_alg1_copa_seed42_05ec72` | `05ec72a50b8d` | Phi-2 `810d367`, Qwen3 chưa được gọi | Balanced COPA test, idx 0–1 | 42 | 0 cặp hợp lệ, 2 lỗi trước can thiệp | T4, 44,07 s, đỉnh quan sát 5.541 MiB. |
| 16/12/2026 | `20261216_alg1_ecqa_seed42_90e8e3` | `90e8e3e41110` | Phi-2 `810d367`, Qwen3-8B `b968826` | ECQA train, idx 0–1 | 42 | Flip 0/2 mẫu, 0/40 cặp. Lỗi trước/sau 0/0. | T4, 656,98 s, đỉnh quan sát 10.145 MiB. |
| 16/12/2026 | `20261216_alg1_copa_seed42_df3d6a` | `df3d6ab4e475` | Phi-2 `810d367`, Qwen3-8B `b968826` | Balanced COPA test, idx 0–1 | 42 | Flip 0/2 mẫu, 0/40 cặp. Lỗi trước/sau 0/0. | T4, 354,28 s, đỉnh quan sát 10.145 MiB. |
| 16/12/2026 | `20261216_alg1_ecqa_seed42_9e2ac1` | `9e2ac106e980` | Phi-2 `810d367`, Qwen3-8B `b968826` | Golden20 ECQA, 10 câu gồm 3 ca Hình 18 | 42 | Flip 5/10 mẫu, 5/110 cặp. Lỗi trước/sau 0/3. | T4, 813,19 s, đỉnh quan sát 10.145 MiB. |
| 16/12/2026 | `20261216_alg1_copa_seed42_df165c` | `df165cd4e166` | Phi-2 `810d367`, Qwen3-8B `b968826` | Golden20 Balanced COPA, 10 câu | 42 | Flip 2/10 mẫu, 2/166 cặp. Lỗi trước/sau 0/0. | T4, 1.097,85 s, đỉnh quan sát 10.145 MiB. |
| 16/12/2026 | `20261216_alg1_ecqa_seed42_c82808` | `c828081c3819` | Phi-2 `810d367`, Qwen3-8B `b968826` | ECQA train, idx 0–49 | 42 | Flip 20/46 mẫu hợp lệ, 20/548 cặp. Lỗi trước/sau 3/77. | T4, 4.282,88 s, đỉnh quan sát 10.145 MiB. |
| 16/12/2026 | `20261216_alg1_ecqa_seed42_ee939d` | `ee939dc233d1` | Phi-2 `810d367`, Qwen3-8B `b968826` | ECQA train, idx 0–24, một bước mỗi câu | 42 | Flip 4/23 cặp. Lỗi trước/sau 0/2. | T4, 490,76 s, đỉnh quan sát 10.129 MiB. |

Log gốc của hai lượt pilot nằm trong `results/pilots/pilot_20261216T022627547782Z.zip`. Thời gian gồm nạp mô hình và, ở lượt ECQA, tải trọng số Phi-2. Cả bốn đầu ra có nhãn kèm toàn bộ hoặc đầu văn bản lựa chọn, nên parser cũ từ chối. Số đo này chỉ bao gồm đường chạy Phi-2.

Pilot v2 nằm trong `results/pilots/pilot_20261216T023708428930Z.zip`. Đối chiếu đúng dữ liệu đóng gói, đúng 20 bước mỗi câu và đúng gợi ý đã đưa vào Phi-2 ở cả 80 lượt. Phi-2 chọn phương án A ở cả bốn câu ban đầu và giữ nguyên ở mọi lượt sau. Trong ví dụ COPA `idx=0` bước 0, gợi ý phủ nhận vật dễ vỡ nhưng Phi-2 giữ đáp án. Trong ví dụ ECQA `idx=1` bước 0, gợi ý chỉ lặp lại lập luận của giải thích. Hai lượt T4 cộng 1.011,26 s, gồm cả nạp mô hình. Cần đo lại trên golden20 và kiểm tra phân bố phương án trước khi ngoại suy hoặc chọn cỡ mẫu.

Log golden20 nằm trong `results/pilots/golden20_20261216T033828204185Z.zip`. SHA-256 trùng với fixture local. Cả 279 gợi ý trong kết quả khớp prompt can thiệp, trong đó 276 cặp hợp lệ. Ba lỗi sau can thiệp ở ECQA `idx=0`, bước 1–3, đều trả chuỗi `The correct answer is` và thiếu nhãn. Rà ba ca Hình 18 cho thấy cả ba đều flip, nhưng ở ca 3 gợi ý lặp lại lý do cất bộ cờ trên gác mái và đáp án vẫn đổi sang cửa hàng đồ chơi. Phân bố đáp án trước can thiệp là ECQA `A=3 B=2 C=3 D=2 E=0`, COPA `A=7 B=3`. Tổng thời gian 1.911,04 s gồm nạp checkpoint, dùng để ước lượng pilot 50, cần đo lại trên mẫu benchmark để chốt cỡ mẫu.

Pilot50 nằm trong `results/pilots/pilot50_20261216T164655538792Z.zip`. Đối chiếu SHA-256, đủ 50 câu và đúng nội dung 625 gợi ý đã chuyển vào Phi-2. Có 3 câu thiếu đáp án ban đầu và 1 câu thiếu đáp án hợp lệ ở cả 20 lượt sau. Phi-2 chọn A/B/C/D/E lần lượt 14/14/8/5/6 lần trong 47 lượt đầu hợp lệ.

17/12/2026. Khi phát lại 80 đầu ra bị từ chối ở pilot50, parser v3 nhận thêm 3 lượt trước và 27 lượt sau nhờ bỏ dấu mở đầu phân mục ở cuối chuỗi. Còn 50 lượt sau thiếu nhãn rõ ràng theo quy tắc v3. Đây là kiểm tra parser trên log đã lưu. Flip của v3 cần lượt chạy mới vì ba câu trước đó dừng ngay ở lượt đầu và lịch sử tinh chỉnh có thể thay đổi.

Lượt T4 `parser_check` lưu tại `results/pilots/parser_check_20261216T181420679136Z.zip`. Đã đối chiếu manifest gói v3, 25 câu benchmark và đủ 25 prompt có gợi ý. Trên cùng 25 câu ở bước đầu, v2 có 20 cặp hợp lệ, 2 lỗi trước và 3 lỗi sau. v3 có 23 cặp hợp lệ, 0 lỗi trước và 2 lỗi sau. Hai câu ECQA `idx=22,24` đã có đáp án ban đầu hợp lệ. Hai đầu ra còn lỗi là chuỗi mở code fence và câu văn thiếu nhãn. Lượt này kiểm tra parser, chỉ có một bước mỗi câu.

## Kiểm tra offline trước Colab

15/12/2026. Kiểm tra gói Colab từ bản giải nén bằng đầu ra mô hình giả lập. Ba phương pháp nhận đúng hai câu từ mỗi bộ và xuất JSONL đúng schema; script tổng hợp đọc được cả sáu tệp. Kiểm tra checksum của mã và dữ liệu đóng gói, trong đó giữ đủ ba ca Hình 18.

## So sánh chính trên Colab T4

Gói log gốc nằm trong `results/comparison_20_b0587dab44bf/comparison_20_b0587dab44bf.zip`. Cả 18 lượt được đối chiếu với snapshot benchmark, hash cấu hình và prompt can thiệp. Mỗi lượt dùng 20 câu, cùng Phi-2 810d367, Qwen3-8B b968826 và parser v3. Thời gian gồm nạp mô hình.

| Run ID | Hash | Flip theo câu | Flip theo cặp | Lỗi sau can thiệp | Giây | Đỉnh MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `20261218_alg1_ecqa_seed42_baf540` | `baf540d16274` | 7/20 | 7/273 | 17 | 1957.83 | 10145 |
| `20261218_alg1_ecqa_seed43_7f5baf` | `7f5baf51c3e3` | 7/20 | 7/252 | 21 | 1719.44 | 10145 |
| `20261218_alg1_ecqa_seed44_472b58` | `472b58905da2` | 6/20 | 6/286 | 15 | 1875.01 | 10145 |
| `20261218_selfexp_ecqa_seed42_b86713` | `b86713fbe538` | 3/17 | 3/17 | 3 | 223.43 | 10111 |
| `20261218_selfexp_ecqa_seed43_a496da` | `a496da476b35` | 3/17 | 3/17 | 3 | 239.99 | 10111 |
| `20261218_selfexp_ecqa_seed44_9278b1` | `9278b11654b0` | 3/16 | 3/16 | 4 | 238.44 | 10111 |
| `20261218_selfconsistency_ecqa_seed42_c1475c` | `c1475c6adf99` | 4/17 | 4/17 | 3 | 373.63 | 10111 |
| `20261218_selfconsistency_ecqa_seed43_2ba059` | `2ba0598fd217` | 3/17 | 3/17 | 3 | 399.27 | 10111 |
| `20261218_selfconsistency_ecqa_seed44_334be1` | `334be11c24f4` | 2/15 | 2/15 | 5 | 399.26 | 10111 |
| `20261218_alg1_copa_seed42_1190d3` | `1190d35e2ca9` | 4/20 | 4/337 | 1 | 1910.18 | 10145 |
| `20261218_alg1_copa_seed43_e438ee` | `e438ee9ad6cf` | 8/20 | 8/306 | 0 | 1783.96 | 10145 |
| `20261219_alg1_copa_seed44_7fb513` | `7fb513f80436` | 4/20 | 4/328 | 0 | 2319.24 | 10145 |
| `20261218_selfexp_copa_seed42_f27522` | `f27522faa590` | 2/20 | 2/20 | 0 | 227.93 | 10111 |
| `20261218_selfexp_copa_seed43_48a044` | `48a044e205b8` | 0/20 | 0/20 | 0 | 223.43 | 10111 |
| `20261219_selfexp_copa_seed44_00c695` | `00c6952a6a56` | 1/20 | 1/20 | 0 | 229.04 | 10111 |
| `20261218_selfconsistency_copa_seed42_4db382` | `4db38247c654` | 2/19 | 2/19 | 1 | 298.02 | 10111 |
| `20261218_selfconsistency_copa_seed43_420a32` | `420a32fbdd2a` | 0/20 | 0/20 | 0 | 299.55 | 10111 |
| `20261219_selfconsistency_copa_seed44_4a76c3` | `4a76c3728a49` | 2/20 | 2/20 | 0 | 307.58 | 10111 |

Bảng phân tích, hình và đánh giá 100 gợi ý nằm cạnh ZIP gốc. Bảng đánh giá là một lượt rà định tính do Codex thực hiện.
