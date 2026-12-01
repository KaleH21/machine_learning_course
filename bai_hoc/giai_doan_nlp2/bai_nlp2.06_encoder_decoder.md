# Bài NLP2.6 – Encoder, decoder và encoder–decoder

> **NLP2 · 2 buổi.** Buổi 1 đọc luồng chú ý. Buổi 2 nối mục tiêu tiền huấn luyện với tác vụ.

## 🎯 Sau bài này bạn có thể

- Vẽ luồng token qua encoder, decoder-only và encoder–decoder.
- Ghép các mục tiêu kiểu BERT, GPT và T5 với các đầu ra phù hợp.
- Đọc nhãn đã che hoặc đã dịch bước trong ví dụ tự tạo.
- Kiểm chứng ảnh hưởng của token tương lai và chuỗi nguồn bằng PyTorch.

## 🔗 Ôn nhanh

Bài 3.12 giới thiệu Transformer. NLP2.3 mô tả encoder–decoder theo trạng thái. NLP2.5 tính attention và mask.

## 🧩 Ba yêu cầu cho cùng phản hồi

Với câu “Bài giảng rõ nhưng âm thanh nhỏ”, phòng đào tạo cần ba đầu ra: nhãn cảm xúc, một đoạn viết tiếp và bản tóm tắt. Mỗi đầu ra cần thấy phần nào của đầu vào? Khi tạo bản tóm tắt, mỗi từ đích được phép đọc phần nào của các từ đích khác?

## 💡 Trực giác

Một người đọc cả hồ sơ trước khi dán nhãn. Một người viết tiếp từ dòng đang có. Một người đọc hồ sơ và đồng thời viết bản tóm tắt từng từ. Ba cách làm khác nhau ở việc mỗi người có thể nhìn phần nào khi ra quyết định.

## 📖 Kiến trúc và mục tiêu học

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Encoder | Bộ mã hóa | Tạo vector theo từng vị trí nguồn. | Biểu diễn câu cho đầu phân loại. |
| Decoder-only | Kiến trúc chỉ có bộ giải mã | Các tầng nhân quả đọc tiền tố và dự đoán tiếp. | GPT viết tiếp phản hồi. |
| Cross-attention | Chú ý chéo | Truy vấn từ đích lấy khóa và giá trị từ nguồn. | Từ đang sinh tham chiếu câu cần tóm tắt. |
| Pretraining | Tiền huấn luyện | Học từ mục tiêu tổng quát trước khi điều chỉnh theo tác vụ. | Học đoán token bị che. |
| Task head | Đầu ra theo tác vụ | Lớp ánh xạ biểu diễn thành kết quả cần dùng. | Đổi vector câu thành ba logit cảm xúc. |

### Ba luồng tiêu biểu

| Họ mô hình | Luồng chú ý | Mục tiêu minh họa | Tác vụ thường dùng |
|---|---|---|---|
| BERT, encoder-only | Nguồn nhìn hai phía, trừ pad. | Đoán token gốc ở vị trí được chọn. | Phân loại câu, nhận diện thực thể. |
| GPT, decoder-only | Mỗi vị trí thấy chính nó và tiền tố. | Đoán token thật kế tiếp. | Viết tiếp, trả lời từ prompt. |
| T5, encoder–decoder | Encoder đọc nguồn. Decoder nhìn tiền tố đích và tham chiếu nguồn. | Khôi phục các đoạn bị che qua chuỗi đích. | Dịch, tóm tắt, tác vụ dạng văn bản sang văn bản. |

Các hàng nối kiến trúc với các mục tiêu tiêu biểu. Chẳng hạn BERT gốc còn học dự đoán quan hệ câu kế tiếp. Nhãn phân loại phản hồi cần đầu ra phù hợp và thường cần dữ liệu tinh chỉnh. Một decoder-only cũng có thể xuất nhãn dưới dạng văn bản. [Bài báo BERT](https://aclanthology.org/N19-1423/) · [Báo cáo GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) · [Bài báo T5](https://jmlr.org/papers/v21/20-074.html)

### Căn nhãn ở ba ví dụ

- **Masked Language Modeling (MLM, mô hình hóa ngôn ngữ với token che).** Đầu vào `bài [MASK] hiểu`, nhãn tại vị trí che là `dễ`. Trong bài ta bỏ qua loss ở vị trí khác. Khi tiền huấn luyện BERT thật, một phần vị trí được chọn có thể dùng token ngẫu nhiên hoặc giữ nguyên.
- **Causal Language Modeling (CLM, mô hình hóa ngôn ngữ nhân quả).** Đầu vào `BOS bài dễ hiểu`, nhãn `bài dễ hiểu EOS`. Logit tại “dễ” chấm “hiểu”. Với xác suất thật 0,25 ở bước đó, cross-entropy của bước là $-\ln(0{,}25)\approx1{,}386$ nat. $\ln$ là log tự nhiên, nat là đơn vị log loss theo cơ số $e$.
- **Span corruption (che đoạn).** T5 thay mỗi đoạn bị lấy đi bằng một **sentinel (token đánh dấu đoạn)**. Nguồn `bài <extra_id_0> nhưng <extra_id_1>` có thể đi với đích `<extra_id_0> dễ hiểu <extra_id_1> hơi dài <extra_id_2>`, theo quy ước đánh dấu kết thúc, rồi EOS.

```text
BERT → nguồn đầy đủ đã che → vector mỗi vị trí → đầu tác vụ
GPT  → tiền tố → chú ý nhân quả → điểm token kế tiếp
T5   → nguồn → encoder → khóa và giá trị
     → tiền tố đích → decoder tham chiếu nguồn → điểm token kế tiếp
```

## 💻 Thực hành trên Colab

### Ô 1 – In dữ liệu và nhãn cho từng mục tiêu

Dùng câu tự tạo. `None` minh họa vị trí bỏ qua trong MLM. Khi chuyển sang tensor để tính loss, dùng chỉ số bỏ qua mà API yêu cầu.

```python
tokens = ["bài", "dễ", "hiểu", "nhưng", "hơi", "dài"]
masked = tokens.copy()
masked[1] = "[MASK]"
masked_labels = [None, "dễ", None, None, None, None]
print("MLM:", list(zip(masked, masked_labels)))

clm_input, clm_labels = ["BOS", *tokens], [*tokens, "EOS"]
print("CLM đầu:", list(zip(clm_input, clm_labels))[:3])

t5_source = ["bài", "<extra_id_0>", "nhưng", "<extra_id_1>"]
t5_target = [
    "<extra_id_0>", "dễ", "hiểu", "<extra_id_1>", "hơi", "dài",
    "<extra_id_2>", "EOS",
]
print("T5:", len(t5_source), len(t5_target))
```

```text
MLM: [('bài', None), ('[MASK]', 'dễ'), ('hiểu', None), ('nhưng', None), ('hơi', None), ('dài', None)]
CLM đầu: [('BOS', 'bài'), ('bài', 'dễ'), ('dễ', 'hiểu')]
T5: 4 8
```

### Ô 2 – Thử có và không có mặt nạ nhân quả

Chạy với PyTorch. Dùng một block chú ý và thay đổi vector tại vị trí cuối. Cùng trọng số giúp cô lập tác động của mask. Đây là block minh họa, chưa huấn luyện.

```python
import torch
from torch import nn

torch.manual_seed(42)
block = nn.TransformerEncoderLayer(
    d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True
).eval()

sequence = torch.randn(1, 3, 8)
changed = sequence.clone()
changed[:, -1, 0] += 3.0
# True ở API Transformer của nn nghĩa là chặn.
blocked_future = torch.ones((3, 3), dtype=torch.bool).triu(1)

with torch.inference_mode():
    full_a, full_b = block(sequence), block(changed)
    causal_a = block(sequence, src_mask=blocked_future)
    causal_b = block(changed, src_mask=blocked_future)

print("Shape:", tuple(full_a.shape))
print("Hai chiều giữ vị trí đầu:",
      torch.allclose(full_a[:, 0], full_b[:, 0]))
print("Nhân quả giữ vị trí đầu:",
      torch.allclose(causal_a[:, 0], causal_b[:, 0]))
```

```text
Shape: (1, 3, 8)
Hai chiều giữ vị trí đầu: False
Nhân quả giữ vị trí đầu: True
```

### Ô 3 – Kiểm tra chú ý chéo

Chạy sau Ô 2. Dùng đầu ra encoder làm memory nguồn. Giữ cùng hai token đích và thay nguồn. Mặt nạ đích chặn vị trí sau. Memory mask đệm có thể cần khi nguồn có pad.

```python
decoder = nn.TransformerDecoderLayer(
    d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True
).eval()

target = torch.randn(1, 2, 8)
target_mask = torch.ones((2, 2), dtype=torch.bool).triu(1)
with torch.inference_mode():
    decoded_a = decoder(target, full_a, tgt_mask=target_mask)
    decoded_b = decoder(target, full_b, tgt_mask=target_mask)
print("Shape đích:", tuple(decoded_a.shape))
print("Giữ nguyên khi đổi nguồn:", torch.allclose(decoded_a, decoded_b))
```

```text
Shape đích: (1, 2, 8)
Giữ nguyên khi đổi nguồn: False
```

## ⚠️ Lỗi thường gặp

- **Cho GPT thấy token tương lai khi học.** Loss có thể thấp vì lộ ngữ cảnh. Thử đổi token tương lai và kiểm tra vị trí đầu.
- **Dùng cùng mục tiêu cho mọi kiến trúc.** Ví dụ chờ BERT gốc sinh tiếp cả câu như GPT. Xem đầu ra và cách tiền huấn luyện.
- **Chấm loss trên pad của đích.** Điểm phụ thuộc độ đệm. Dùng mask loss hoặc chỉ số bỏ qua.
- **Đảo nguồn và đích ở cross-attention.** Shape đầu ra phải theo số truy vấn đích. Kiểm tra số bước trước khi nối head.

## 🌍 Ứng dụng

- Giáo dục dùng encoder và đầu phân loại để phân luồng phản hồi.
- Vận hành dùng decoder-only để soạn nháp theo tiền tố.
- Truyền thông dùng encoder–decoder để sinh bản tóm tắt từ một bài viết nguồn.

## 📝 Tóm tắt

Kiến trúc quy định luồng chú ý. Mục tiêu tiền huấn luyện quy định dữ liệu đích và vị trí phải học. Đầu tác vụ quy định hình dạng kết quả dùng thật.

```text
Chọn tác vụ → chọn đầu ra → xem luồng chú ý → căn mục tiêu
  ├─ Nhãn       → encoder + đầu phân loại
  ├─ Viết tiếp  → dự đoán token theo tiền tố
  └─ Chuyển câu → encoder + decoder có chú ý chéo
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. BERT gốc dùng kiến trúc nào? A. Encoder-only · B. Decoder-only · C. RNN · D. Naive Bayes
2. Query trong cross-attention của decoder đến từ đâu? A. Luôn từ nguồn · B. Từ chuỗi đích đang xử lý · C. Từ seed · D. Từ loss
3. GPT kiểu causal học gì? A. Đếm lớp · B. Ghép hai ảnh · C. Token tiếp theo theo tiền tố · D. Phục hồi mọi ô che qua hai phía
4. T5 dùng sentinel để làm gì? A. Thay mọi pad · B. Ghi nguồn URL · C. Lưu seed · D. Đánh dấu các đoạn bị che

**Vận dụng**

5. Trong CLM của Ô 1, nhãn tại đầu vào “bài” là gì? A. “dễ” · B. “bài” · C. BOS · D. None
6. Nguồn có 3 vị trí, đích có 2. Cross-attention cho bao nhiêu vị trí đầu ra? A. 3 · B. 2 · C. 5 · D. 6
7. Với xác suất đúng 0,25, loss đúng gần bao nhiêu? A. 0,25 · B. 4 · C. 1,386 nat · D. 0
8. MLM chỉ chấm `[MASK]` ở ví dụ một vị trí che. Các vị trí còn lại? A. Gán toàn bộ nhãn cảm xúc · B. Cộng mọi loss · C. Dịch một bước · D. Dùng chỉ số bỏ qua

**Phân tích**

9. Sửa token tương lai và đầu ra vị trí đầu thay đổi khi cần causal. Nên kiểm tra gì? A. Chiều và quy ước mask · B. Tên file · C. Số lớp cảm xúc · D. Độ phân giải màn hình
10. Decoder-only có thể phân loại bằng cách nào? A. Không thể sinh chữ · B. Sinh nhãn dạng văn bản theo prompt · C. Đổi thành Naive Bayes · D. Bắt buộc dùng encoder riêng

## 🛠️ Thực hành


1. **Cơ bản.** Đổi từ bị che ở Ô 1. Kiểm tra mask và nhãn thật có cùng vị trí.
2. **Trung bình.** Dùng 16 câu train của [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback), nạp bằng Ô 1 [NLP1.8](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md). Dùng mBERT từ Ô 2 [NLP2.4](bai_nlp2.04_token_con_bpe_wordpiece_unigram.md) để tạo dữ liệu MLM minh họa. Gợi ý chọn token nội dung đầu mỗi câu và bỏ qua các vị trí còn lại.
3. **Thử thách.** Đề xuất đầu ra mô hình cho một nhiệm vụ gồm nhãn cố định và một câu giải thích. Đạt khi có cách chấm hai phần và giải thích lựa chọn kiến trúc cùng mục tiêu học.

```python
# TODO 1: Chọn một vị trí che khác.
# TODO 2: Tạo input_ids đã che và labels với -100 tại vị trí bỏ qua.
# TODO 3: Định dạng kết quả và thước đo của mỗi phần.
ignore_index = -100
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Encoder thường thấy gì? | Các vị trí nguồn hợp lệ. |
| GPT dự đoán gì khi tiền huấn luyện? | Token kế tiếp. |
| K và V của chú ý chéo đến đâu? | Từ biểu diễn nguồn của encoder. |
| Masked LM chấm vị trí nào? | Các vị trí được chọn theo mục tiêu. |
| Sentinel của T5 để làm gì? | Đánh dấu đoạn bị che và nối với đích. |

## 🚀 Sang bài sau

Logits ở bước cuối cho nhiều token ứng viên. [NLP2.7](bai_nlp2.07_sinh_van_ban_va_giai_ma.md) so cách chọn token và cách dừng.

## 🔒 Đáp án

### Trắc nghiệm

1. **A.** BERT dùng các tầng encoder. B là họ GPT, C và D là kiến trúc khác.
2. **B.** Đích đặt truy vấn, nguồn giữ K và V. A đảo hai phía, C và D không sinh query theo vị trí.
3. **C.** Dự đoán kế tiếp dùng lịch sử. A và B là tác vụ khác, D là kiểu MLM.
4. **D.** Sentinel gắn nguồn với đoạn cần phục hồi. A, B và C không dùng vai trò này.
5. **A.** Nhãn được dịch sang token sau. B đứng cùng vị trí, C mở câu, D bỏ loss.
6. **B.** Có một output cho mỗi query đích. A đếm khóa, C cộng độ dài, D đếm cặp.
7. **C.** Dùng âm log tự nhiên. A là xác suất, B là nghịch đảo, D cần xác suất 1.
8. **D.** Ví dụ chấm vị trí đã chọn. A là tác vụ khác, B đổi mục tiêu, C dùng kiểu causal.
9. **A.** Có thể tương lai đang được nhìn. B, C và D không chi phối phép chú ý.
10. **B.** Có thể yêu cầu một nhãn hợp lệ và chấm đầu ra. A sai chức năng, C và D không cần.

### Lời giải thực hành


1. Chẳng hạn che “dài” ở chỉ số 5. Chỉ phần tử 5 của `masked_labels` có giá trị “dài”.
2. Chạy dưới đây sau khi nạp `source` và `tokenizers`. Mỗi hàng có một nhãn hợp lệ. Đây là dữ liệu minh họa, BERT thật chọn nhiều vị trí theo chiến lược lấy mẫu.
3. Ví dụ cho đầu ra `{"label": ..., "explanation": ...}` bằng encoder–decoder. Chấm Macro-F1 cho nhãn và chấm giải thích theo bằng chứng trong phản hồi. Báo riêng tỉ lệ sai định dạng.

```python
bert = tokenizers["mBERT"]
mask_id = bert.token_to_id("[MASK]")
examples = source["train"]["sentence"][:16]
mlm_rows = []
for row in bert.encode_batch(examples):
    ids = row.ids.copy()
    labels = [-100] * len(ids)
    i = row.special_tokens_mask.index(0)
    labels[i], ids[i] = ids[i], mask_id
    mlm_rows.append((ids, labels))

assert all(sum(label != -100 for label in y) == 1 for _, y in mlm_rows)
print(len(mlm_rows), mlm_rows[0])
```
