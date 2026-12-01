# Bài NLP2.4 – Token con, BPE, WordPiece và Unigram

> **NLP2 · 2 buổi.** Buổi 1 thử quy tắc tạo token con. Buổi 2 đọc dữ liệu đầu vào của hai mô hình.

## 🎯 Sau bài này bạn có thể

- Phân biệt tách từ với mã hóa token con.
- Tính một bước BPE, so trực giác WordPiece và Unigram.
- Đọc token, ID, token đặc biệt, padding, truncation và attention mask.
- So cùng mẫu tiếng Việt với tokenizer mBERT và GPT-2.

## 🔗 Ôn nhanh

NLP1.2–NLP1.3 chuẩn hóa và tách văn bản. NLP2.2 dùng mảnh ký tự để tạo vector. Bài này dùng token con làm đơn vị trực tiếp của dãy ID.

## 🧩 Một cụm, hai dãy số

Gửi “Học máy vui 😊” vào hai mô hình. Một tokenizer dùng mảnh có tiền tố `##`. Tokenizer kia in ra các ký hiệu trông lạ. Bạn cần giải thích vì sao không thể gửi ID từ bộ thứ nhất sang bộ thứ hai.

## 💡 Trực giác

Hai bộ chữ rời có thể dùng các mảnh khác nhau để ghép cùng một câu. Mỗi bộ tự đánh số mảnh. Số 104 trong hai hộp có thể chỉ hai mảnh khác nhau.

## 📖 Học và dùng từ vựng token con

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Subword tokenization | Mã hóa token con | Chia văn bản thành mảnh trong từ vựng của tokenizer. | Một tiếng có thể thành nhiều mảnh. |
| Token ID | Mã số token | Chỉ số tra vector trong mô hình đi kèm. | `[CLS]` của mBERT có ID 101. |
| Special token | Token đặc biệt | Mục dành riêng cho một vai trò. | `[SEP]` ngăn cách hoặc kết thúc câu trong mBERT. |
| Padding | Đệm độ dài | Thêm vị trí đệm cho các chuỗi cùng shape theo lô. | Câu ngắn thêm `[PAD]`. |
| Truncation | Cắt chuỗi | Giới hạn số token đưa vào, kể cả token đặc biệt. | Giới hạn tám token có thể mất cuối câu. |
| Attention mask | Mặt nạ chú ý | Đánh dấu vị trí thật và vị trí đệm trong ví dụ. | `1` cho token thật, `0` cho pad. |

### Ba cách học mảnh

- **Byte-Pair Encoding (BPE, mã hóa cặp thường gặp)** lặp việc gộp cặp kề nhau có tần suất cao. Ví dụ “an”, “an”, “am” cho cặp `a n` hai lượt, `a m` một lượt. Sau một lần gộp, hai từ đầu thành mảnh `an`. GPT-2 dùng bản bắt đầu từ byte, có thể biểu diễn ký tự Unicode bằng nhiều mảnh byte. [Tài liệu BPE](https://huggingface.co/docs/course/en/chapter6/5)
- **WordPiece (mã hóa theo mảnh từ)** trong cách minh họa của Hugging Face ưu tiên cặp hay đi với nhau tương đối so với tần suất từng mảnh. Điểm cho cặp $(a,b)$ là $c(a,b)/(c(a)c(b))$. Các $c$ là số lượt trong tập học. Với cặp có 4 lượt và hai mảnh có 10, 5 lượt, điểm quy ước là $4/(10\times5)=0{,}08$. Đây là điểm xếp hạng, không phải xác suất. Khi mã hóa, mBERT khớp mảnh hợp lệ dài nhất từ trái sang phải, với `##` đánh dấu mảnh tiếp nối. Nếu một đơn vị không thể tách hoàn chỉnh, nó có thể thành `[UNK]`. [Tài liệu WordPiece](https://huggingface.co/docs/course/en/chapter6/6)
- **Unigram (mô hình xác suất mảnh độc lập)** bắt đầu với tập mảnh ứng viên lớn rồi loại dần mảnh sao cho tổn thất tăng ít. Khi giải mã, chọn một cách phân tách có tích xác suất mảnh cao. Nếu $p(\text{an})=0{,}15$, $p(\text{a})=0{,}4$, $p(\text{n})=0{,}3$, trong đó $p$ là xác suất mảnh, cách `an` có điểm $0{,}15$ và cách `a n` có điểm $0{,}12$. Các mảnh khác dùng phần xác suất còn lại. T5 là một ví dụ dùng Unigram qua SentencePiece. [Tài liệu Unigram](https://huggingface.co/docs/course/en/chapter6/7)

Tiếng Việt có thể tách “học sinh” thành từ theo quy ước rồi mới mã hóa token con nếu checkpoint yêu cầu. Làm theo tài liệu checkpoint. Trong bài này, hai tokenizer nhận cùng văn bản gốc. Mặt nạ đệm của tokenizer khác mặt nạ nhân quả ở NLP2.5. Các số `1` và `0` phải được chuyển theo quy ước API của mô hình.

## 💻 Thực hành trên Colab

### Ô cài thư viện

Cài riêng nếu cần. Các ô sau chỉ tải tệp tokenizer, dùng CPU và không tải trọng số mô hình.

```python
%pip install tokenizers==0.21.4
```

### Ô 1 – Đếm một bước BPE

Dùng ba từ minh họa. Lần này bỏ qua ký hiệu biên, giữ mỗi từ thành một dãy riêng.

```python
from collections import Counter

examples = ["an", "an", "am"]
pairs = Counter(pair for word in examples for pair in zip(word, word[1:]))
winner = pairs.most_common(1)[0]
print(sorted(pairs.items()))
print("Gộp:", "".join(winner[0]), winner[1])
```

```text
[(('a', 'm'), 1), (('a', 'n'), 2)]
Gộp: an 2
```

### Ô 2 – So tokenizer trên tiếng Việt

Chạy sau ô cài. Dùng tệp cấu hình cố định của [mBERT](https://huggingface.co/google-bert/bert-base-multilingual-cased) và [GPT-2](https://huggingface.co/openai-community/gpt2). Đầu vào tự tạo là một câu có dấu và emoji. `decode` giúp xem ký hiệu byte sau khi ghép lại.

```python
from urllib.request import urlopen

from tokenizers import Tokenizer

checkpoints = {
    "mBERT": (
        "google-bert/bert-base-multilingual-cased",
        "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
    ),
    "GPT-2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
}
tokenizers = {}
for name, (repo, revision) in checkpoints.items():
    url = f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json"
    with urlopen(url, timeout=60) as response:
        tokenizers[name] = Tokenizer.from_str(response.read().decode("utf-8"))

text = "Học máy vui 😊"
for name, tokenizer in tokenizers.items():
    row = tokenizer.encode(text)
    print(name, "số token:", len(row.ids))
    print("Token:", row.tokens)
    print("ID:", row.ids)
    print("Token đặc biệt:", row.special_tokens_mask)
    print("Ghép lại:", tokenizer.decode(row.ids, skip_special_tokens=False))
```

| Tokenizer | Số token | Điểm cần quan sát |
|---|---:|---|
| mBERT | 6 | `[CLS]` có ID `101`, emoji ra `[UNK]` có ID `100`, `[SEP]` có ID `102`. |
| GPT-2 | 12 | Không tự thêm token biên cho câu đơn. Ghép lại được `Học máy vui 😊`. |

Dấu hiển thị như `Ġ` có thể đánh dấu byte khoảng trắng. Chuỗi bị quy thành `[UNK]` trong mBERT không thể khôi phục emoji gốc từ ID.

### Ô 3 – Đọc mask sau cắt và đệm

Chạy sau Ô 2. Dùng mBERT vì nó có token đệm sẵn. Câu dài bị giới hạn ở tám token. Tìm `0` ở phần đệm của câu ngắn.

```python
bert = tokenizers["mBERT"]
long_text = "Phòng máy sạch nhưng mạng chậm và giảng viên chưa hỗ trợ."
batch = ["Tốt.", long_text]

print("Độ dài gốc:", [len(bert.encode(s).ids) for s in batch])
bert.enable_truncation(max_length=8)
bert.enable_padding(pad_id=bert.token_to_id("[PAD]"), pad_token="[PAD]")
for row in bert.encode_batch(batch):
    print(row.tokens, row.attention_mask)
# Trả cấu hình về không cắt và không đệm cho các phép đo tiếp.
bert.no_padding()
bert.no_truncation()
```

```text
Độ dài gốc: [5, 17]
['[CLS]', 'T', '##ốt', '.', '[SEP]', '[PAD]', '[PAD]', '[PAD]'] [1, 1, 1, 1, 1, 0, 0, 0]
['[CLS]', 'Phòng', 'máy', 's', '##ạch', 'nhưng', 'mạng', '[SEP]'] [1, 1, 1, 1, 1, 1, 1, 1]
```

Mỗi hàng có tám vị trí sau đệm. Hàng dài có tám giá trị `1`, gồm hai token biên. Phần bị cắt chứa “chưa hỗ trợ”, một tín hiệu có thể cần cho phân loại cảm xúc.

## ⚠️ Lỗi thường gặp

- **Trộn ID giữa hai checkpoint.** Cùng số tra nhầm vector. Lưu model và tokenizer theo cặp.
- **Đếm chữ thay cho token.** Emoji hoặc chữ có dấu có thể tạo nhiều mảnh. Đo bằng tokenizer thật.
- **Cắt mà bỏ qua phần cuối.** Kiểm tra câu có “nhưng” hoặc phủ định ở đoạn bị bỏ. Báo tỷ lệ vượt giới hạn.
- **Dùng `special_tokens_mask` thay `attention_mask`.** Token đặc biệt thật vẫn có thể cần được chú ý. In cả hai trường trước khi chuyển API.

## 🌍 Ứng dụng

- Giáo dục đo tỉ lệ câu khảo sát bị cắt trước khi chọn độ dài.
- Tìm kiếm đa ngôn ngữ kiểm tra cách tokenizer chia tên và lỗi gõ.
- Xử lý tài liệu theo lô dùng padding động để giảm phần đệm.

## 📝 Tóm tắt

Token con, ID và token đặc biệt phụ thuộc checkpoint. BPE gộp cặp, WordPiece khớp mảnh theo từ vựng, Unigram chọn phân tách theo điểm. Dùng mask để phân biệt pad khi đã đệm.

```text
Văn bản → chuẩn hóa và tách sơ bộ theo checkpoint → token con
       → ID và token đặc biệt → cắt và đệm → mask
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Cùng token ID trong hai từ vựng có nghĩa gì? A. Luôn cùng mảnh · B. Tùy từ vựng · C. Luôn là pad · D. Luôn cùng vector
2. BPE trong Ô 1 chọn cặp theo gì? A. Điểm F1 · B. Độ dài câu · C. Tần suất kề nhau · D. Seed
3. `##` trong mBERT thường báo gì? A. Mảnh tiếp nối · B. Bắt đầu cả câu · C. Đệm · D. Cắt
4. Unigram chọn cách tách theo gì? A. Tên mô hình · B. Mảnh đơn ngắn nhất · C. Số chữ hoa · D. Điểm xác suất phân tách

**Vận dụng**

5. Chuỗi dài 4 và 7, padding động đúng theo độ dài lớn nhất. Dài bao nhiêu? A. 11 · B. 7 · C. 4 · D. 3
6. Giới hạn 8 có 2 token biên. Tối đa bao nhiêu token nội dung? A. 8 · B. 7 · C. 6 · D. 2
7. Ở Ô 3, vị trí pad có mask nào? A. 0 · B. 1 · C. ID pad luôn là 1 · D. Không có mask
8. Hai cách Unigram cho điểm 0,15 và 0,12. Chọn gì? A. Cách thứ hai · B. Cả hai luôn · C. Tùy ID cuối · D. Cách thứ nhất

**Phân tích**

9. Một tokenizer cho ít token hơn trên tập câu. Có kết luận mô hình tốt hơn không? A. Có ở mọi tác vụ · B. Cần đo hiệu quả tác vụ riêng · C. Có nếu có emoji · D. Có nếu cả hai dùng CPU
10. Vì sao không dựng mask chỉ từ ID nếu dùng chung ID cho EOS và pad? A. Vì ID luôn là số âm · B. Vì câu không có EOS · C. Hai vị trí có thể cùng ID nhưng vai trò khác · D. Vì cần tăng vocab

## 🛠️ Thực hành


1. **Cơ bản.** Thử `["an", "am", "am"]` ở Ô 1. Đếm từng cặp rồi gọi `most_common`.
2. **Trung bình.** Dùng 100 câu validation đầu từ [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback), nạp qua Ô 1 [NLP1.8](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md). So trung vị token và số câu dài hơn 32. Gợi ý đo trước truncation và ghi quy ước token đặc biệt.
3. **Thử thách.** Tạo bộ kiểm thử cho tên, từ lẫn tiếng Anh, dấu thanh và emoji. Đạt khi ghi số token, token lạ, nội dung bị cắt và liên hệ với một tác vụ cụ thể.

```python
# TODO 1: Thay ba từ rồi đếm cặp lại.
# TODO 2: Đo lengths cho từng tokenizer trên cùng validation.
# TODO 3: Ghi chuỗi gốc, token con và phần bị cắt.
sample = "TS. An hướng dẫn machine learning 😊"
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Token con là gì? | Một mảnh được mã hóa bằng mục từ vựng. |
| BPE làm gì khi học? | Gộp các cặp mảnh hay kề nhau. |
| WordPiece tiếp nối đánh dấu thế nào trong mBERT? | Tiền tố ##. |
| Padding khác truncation thế nào? | Đệm thêm vị trí, cắt bớt chuỗi. |
| Mask của batch phân biệt gì? | Vị trí thật và vị trí đệm. |

## 🚀 Sang bài sau

Sau khi có ID và mask đệm, mỗi token lấy thông tin từ các token khác thế nào? [NLP2.5](bai_nlp2.05_self_attention_vi_tri_mat_na.md) tính các trọng số bằng tay.

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** ID là chỉ số cục bộ. A và D áp đặt sự tương đương, C chỉ đúng ở ID đệm của từng bộ.
2. **C.** Đếm các cặp kề. A, B và D không phải tiêu chí ở ô này.
3. **A.** Tiền tố biểu thị mảnh sau. B thường do token biên, C và D là thao tác độ dài.
4. **D.** So tích xác suất hoặc tổng log. A, B và C chưa cho điểm.
5. **B.** Dùng 7 cho cả hai. A là tổng, C là min, D là số pad của hàng ngắn.
6. **C.** Hai vị trí dành cho biên. A và B chưa trừ đủ, D đếm biên.
7. **A.** Mask 0 chỉ đệm. B dành token thật, C trộn ID và mask, D bỏ mất thông tin.
8. **D.** 0,15 lớn hơn. A dùng điểm nhỏ, B không có hòa, C không liên quan.
9. **B.** Độ dài là chi phí, chất lượng cần chấm. A, C và D thiếu kết quả tác vụ.
10. **C.** Mask dựa trên vị trí thật và đệm. A, B và D không cần để giải thích.

### Lời giải thực hành


1. Cặp `a m` có hai lượt, `a n` một lượt. Mảnh được gộp đầu là `am`.
2. Chạy dưới đây sau Ô 3 và sau khi nạp `source`. Số đo tính token đặc biệt theo từng checkpoint và lấy chung mẫu câu.
3. Đo ví dụ có emoji, tên “An Bình” và biến thể Unicode trước/sau NFC. Với tác vụ nhận diện tên, kiểm tra tên có đủ mảnh trước giới hạn và ghi các ví dụ tokenizer tạo `[UNK]`.

```python
from statistics import median

rows = source["validation"]["sentence"][:100]
for name, tokenizer in tokenizers.items():
    lengths = [len(row.ids) for row in tokenizer.encode_batch(rows)]
    print(name, median(lengths), sum(n > 32 for n in lengths))
```
