# faithkv-lab

Mô phỏng đồ chơi của **FaithKV** — sụp đổ độ trung thực nội dung
(*faithfulness collapse*) khi chia sẻ KV cache xuyên mô hình
(arXiv:2612.28330, *FaithKV: Diagnosing and Mitigating Faithfulness Collapse
in Heterogeneous KV-Cache Collaboration*, nộp 17/12/2026).

Ý tưởng của bài báo: mô hình nhỏ trên thiết bị chia sẻ KV cache tính sẵn từ
lịch sử riêng dài, nhiều nhiễu cho LLM mạnh hơn ở edge, không gửi văn bản
gốc. Nhưng baseline KV xuyên mô hình thoái hoá thành một "soft prompt"
không nhạy nội dung: câu trả lời trông hợp lý nhờ prior của mô hình edge,
còn lịch sử donor gần như không điều khiển đầu ra. FaithKV đáp lại bằng bắt
tay hai góc nhìn bất đối xứng, tải lên thưa/low-bit thích ứng băng thông, và
bộ dịch phía edge khoá vào không gian con gốc + huấn luyện tương phản theo
donor. Tác giả công bố (chưa tự tái lập ở đây): lưu lượng vài chục đến vài
trăm KiB, Δ phản thực mạnh nhất trong các benchmark đã thử.

## Mô hình ở đây

Hidden state trong R^24. Lịch sử 256 token: hầu hết là *nhiễu* sống gần một
không gian con chủ đề hạng 8 (thành phần chủ đề chung + biến thiên trong
không gian con + jitter đẳng hướng nhỏ), chôn một token *kim* sự kiện
`h = 3·key[entity] + 3·code[answer] + 0,3·topic` — hướng key/value nằm
ngoài không gian con chủ đề và hiếm trong mọi tập hiệu chuẩn (1% token).
Donor chiếu KV qua cơ sở riêng chiều 16, edge qua cơ sở riêng chiều 24; bộ
dịch donor→edge là ridge regression trên 4.000 token hiệu chuẩn. Edge hỏi
entity, attention trên KV đã dịch, decode đáp án theo codebook cộng prior
lệch (đáp án phổ biến nhất 43%) vào logit — nên cache sụp đổ vẫn ăn điểm
prior. Trung bình 4 seed × 150 episode/ô. Số dưới đây là số mô phỏng đồ
chơi, không phải số của bài báo.

Chỉ số: **acc** độ chính xác đáp án; **flip** tỉ lệ đầu ra đi theo khi hoán
đổi đáp án của kim trong lịch sử donor (phản thực); **Δ** độ tụt accuracy
sau hoán đổi (soft prompt không nhạy nội dung có Δ = 0 đúng tuyệt đối);
**mass** attention đặt lên kim.

## Phát hiện chính

- **MSE đẹp, nội dung chết.** Ridge thường có MSE KV đã dịch trên token
  nhiễu thấp nhất nhóm dịch được (0,144) nhưng MSE trên kim 0,830 (gấp
  5,8×) và Δ = 0,013 — ngang soft prompt (Δ = 0, acc 0,393) và nối KV trực
  tiếp không dịch (Δ = 0,002). Native edge KV: acc 0,613, Δ 0,450. Cơ chế:
  phương sai hiệu chuẩn bị không gian con chủ đề chi phối, nên ridge tối ưu
  MSE co đúng các hướng sự kiện hiếm; khoảng logit attention và tín hiệu
  value của kim bị nhân về gần 0, attention thành đều trên nhiễu, đầu ra là
  đoán prior.
- **Co rút (shrinkage) là núm sụp đổ.** λ ridge 0,001 → Δ 0,148; λ 0,1 → Δ
  0,010; λ 3 → Δ 0,002, trong khi acc *tăng* 0,335 → 0,377 khi λ 0,3 → 3
  (càng sụp càng giống prior, càng "đúng" theo phân phối đáp án lệch).
  Thêm kim vào hiệu chuẩn gần như không cứu: needle_frac 0 → 0,2 chỉ đưa
  Δ 0,015 → 0,033; phải tới 50% kim Δ mới 0,093. Vấn đề không phải thiếu
  dữ liệu sự kiện mà là trọng số loss.
- **Tương phản theo donor cứu được, và thắng cả oracle MSE.** Upweight token
  hiệu chuẩn có phần dư lớn ngoài không gian con chủ đề (giống sự kiện):
  contrast_w 0 → 30 → 300 đưa Δ 0,013 → 0,225 → 0,263, MSE kim 0,830 →
  0,288, giá là MSE nhiễu 0,144 → 0,185. Oracle translator dân số
  `W_e·pinv(W_d)` — tối ưu MSE tuyến tính — chỉ Δ 0,173: **bộ dịch tối ưu
  MSE không phải bộ dịch tối ưu truy hồi**, và huấn luyện tương phản vượt
  nó vì nó tối ưu đúng đại lượng Δ đo. Chuẩn hoá norm/neo không gian con
  đơn thuần không cứu (Δ 0,017/0,035); contrastive + norm Δ 0,237.
- **Tải lên thưa thắng tải lên toàn bộ.** Chọn token phía donor theo *phần
  dư ngoài không gian con chủ đề* (residual novelty): m = 4/256 token giữ
  kim 99,5%, acc 0,688, Δ 0,552 — cao hơn cả native KV toàn lịch sử
  (0,613/0,450) vì chọn lọc loại luôn đối thủ nhiễu khỏi softmax. Δ giảm
  đơn điệu khi m tăng (m = 256: 0,225): trong mô hình này, băng thông thừa
  mua thêm nhiễu. Ở m = 16, residual (Δ 0,470) ngang oracle biết kim
  (0,480); novelty thô 0,300 (giữ kim 67%); chọn theo query sketch bắt tay
  giữ kim 90% nhưng Δ chỉ 0,298 — nó giữ luôn các token giống key nhất, tức
  đối thủ attention mạnh nhất; chọn theo norm giữ kim 8,3% ≈ ngẫu nhiên
  (kim không hề có norm lớn).
- **Ít token, nhiều bit thắng nhiều token, ít bit.** Cùng 256 byte: m=64×1
  bit Δ 0,100; m=32×2 bit 0,370; m=16×4 bit 0,482; m=8×8 bit 0,503; m=4×16
  bit 0,552. Tại m=32, 2 bit đã gần như không mất (Δ 0,370 so 0,403 không
  lượng tử), 1 bit sụp còn 0,148. Ngân sách byte nên chi cho chọn lọc trước,
  độ chính xác sau — nhưng đừng xuống 1 bit.
- **Prior càng mạnh, accuracy càng nói dối.** Prior strength 0 → 4: ridge
  acc 0,123 → 0,390 trong khi Δ 0,023 → 0,000; contrastive Δ 0,200 →
  0,063. Mọi bảng xếp hạng bằng acc thuần ở prior mạnh đều xếp cache sụp đổ
  lên trên cache trung thực yếu hơn.
- **Các vách đá còn lại.** Chiều donor 8 → Δ 0,015 (sụp hẳn), 12 → 0,227,
  24 → 0,372, nhưng 32 lại tụt 0,338 (chiều thừa mang nhiễu hiệu chuẩn).
  Hiệu chuẩn 256 token Δ 0,045, 1.024 → 0,172, bão hoà ~4.000. Lệch chủ đề
  hiệu chuẩn 0,5 cắt Δ còn 0,093 (lệch lớn hơn lại đỡ hơn — hiệu chuẩn phủ
  rộng hơn). Lịch sử dài dần ăn Δ (N 32 → 1.024: 0,362 → 0,148) ngay cả khi
  tải toàn bộ. Kim yên lặng quiet 0,6: Δ 0,068; quiet 0,8: giữ kim chỉ
  12,8%, Δ 0 — chọn lọc residual mù kim yếu.
- **Hai bước nhảy giấu sụp đổ.** Truy hồi hai kim nối chuỗi: hop1 native
  0,493, ridge 0,112, contrastive 0,298 — nhưng acc cuối gần như bằng nhau
  (0,382/0,352/0,357) nhờ prior đỡ. Chỉ đo bước trung gian hoặc Δ mới thấy.
- **Chọn tập tối ưu ≠ giữ kim + token lạ nhất.** Oracle liệt kê mọi tập
  m=4 từ N=18 (native KV) đạt acc 0,894; greedy residual chỉ 0,381 vì ba
  token lạ nhất còn lại là đối thủ attention mạnh nhất. Mục tiêu chọn lọc
  đúng là "giữ sự kiện, loại đối thủ", không phải "giữ token bất thường".

Giới hạn: một lớp attention tuyến tính, bộ dịch tuyến tính, nhiễu hạng thấp
và kim trực giao chủ đề là giả định dựng sẵn — mô hình này kiểm chứng *cơ
chế* co rút hướng hiếm + prior che sụp đổ + tương phản/chọn lọc cứu Δ,
không tái lập số liệu FaithKV trên mô hình thật. Hướng v0.2: bộ dịch phi
tuyến/MLP, nhiều lớp với KV từng lớp khác cơ sở, kim multi-hop tải thưa,
chọn lọc tối ưu hoá trực tiếp Δ ước lượng phía donor, prior học được thay
vì cố định.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 23 test
python3 benchmarks/bench_faithkv.py        # 15 bảng, ~63 giây
```

Cần Python ≥ 3.10 và numpy.

## English summary

Toy simulation of Faithfulness collapse in cross-model KV-cache sharing
(FaithKV, arXiv:2612.28330). A donor model's KV for a long, noisy private
history is translated into an edge model's KV basis by ridge regression;
history noise lives near a low-rank topic subspace while a buried needle
fact points outside it. Plain MSE-optimal ridge reconstructs the noise bulk
well (relative MSE 0.144) but shrinks the rare needle directions, so the
counterfactual donor-swap delta collapses to 0.013 — a content-insensitive
soft prompt whose accuracy is propped up by the answer prior (stronger
prior raises collapsed accuracy 0.123→0.390 while delta stays 0).
Donor-contrastive upweighting of off-subspace calibration tokens recovers
delta to 0.225–0.263, beating even the population MSE-oracle translator
(0.173). Sparse residual-novelty upload of just 4/256 tokens beats full
upload and native KV (delta 0.552) by also removing attention competitors;
at equal bytes, fewer tokens at more bits wins, and 2 bits is nearly
lossless while 1 bit collapses. Two-hop retrieval hides the collapse in
final accuracy while hop-1 accuracy falls 0.493→0.112 under ridge.
