# Bài NLP2.2 – Word2Vec, FastText và embedding tĩnh

> **NLP2 · 2 buổi.** Buổi 1 tạo cặp ngữ cảnh và tính cosine. Buổi 2 huấn luyện Word2Vec và FastText trên CPU.

## 🎯 Sau bài này bạn có thể

- Tạo cặp huấn luyện Skip-gram từ một câu.
- Tính cosine và dùng nó tìm láng giềng.
- Kiểm tra từ ngoài từ vựng với hai mô hình.
- Phân biệt dữ liệu học của Word2Vec, FastText và GloVe.

## 🔗 Ôn nhanh

NLP1.3 chọn đơn vị từ hoặc tiếng. NLP2.1 đếm cặp lân cận. Bài 1.6 ôn vector và tích vô hướng.

## 🧩 Câu hỏi cho bảng từ điển

Bạn gõ “đẹppp” trong phần tìm phản hồi về giao diện. Từ này chưa có trong tập học. Có thể dùng các mảnh ký tự nó chia sẻ với “đẹp” để tạo một biểu diễn hữu ích không?

## 💡 Trực giác

Hãy xếp thẻ từ lên bàn theo các câu chúng thường xuất hiện. Các thẻ như “phòng_máy” và “phòng_học” có thể ở gần nếu cùng đi với “sạch” và “rộng”. Với thẻ chưa từng thấy, FastText có thể ghép biểu diễn từ những mảnh chữ từng gặp.

## 📖 Từ ngữ cảnh đến vector

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Static embedding | Vector nhúng tĩnh | Một mục từ có cùng vector qua các câu. | “đường” có một vector dù nói về giao thông hay đồ ngọt. |
| Skip-gram | Dự đoán token lân cận | Lấy token trung tâm để dự đoán các token quanh nó. | “máy” dự đoán “phòng” và “sạch”. |
| CBOW | Túi từ ngữ cảnh liên tục | Tổng hợp các token quanh một vị trí để dự đoán token trung tâm. | “phòng”, “sạch” dự đoán “máy”. |
| Negative sampling | Lấy mẫu âm | Học phân biệt cặp thật với các cặp giả lấy từ phân bố nhiễu. | Ghép “máy” với một token lấy ngẫu nhiên. |
| Co-occurrence | Đồng xuất hiện | Thống kê các token xuất hiện gần nhau. | Đếm “phòng” cạnh “máy” trên toàn train. |

### Ba cách học

- **Word2Vec** học vector từ tác vụ dự đoán ngữ cảnh. Với “phòng máy sạch” và cửa sổ một bước mỗi bên, “máy” tạo hai cặp dương `(máy, phòng)` và `(máy, sạch)`. Mẫu âm là đối chứng lấy từ phân bố nhiễu và đôi khi có thể trùng một ngữ cảnh hợp lệ. [Bài báo Word2Vec và lấy mẫu âm](https://arxiv.org/abs/1310.4546)
- **FastText** học thêm vector n-gram ký tự. Với dấu biên, “đẹp” cho trigram `<đẹ`, `đẹp` và `ẹp>`. Từ có mục riêng dùng cả đặc trưng toàn từ và các mảnh ký tự. Từ ngoài từ vựng có thể dùng các mảnh ký tự để tạo vector. Chất lượng phụ thuộc mảnh từng được học. [Bài báo FastText](https://aclanthology.org/Q17-1010/)
- **GloVe** học trên thống kê đồng xuất hiện toàn tập. Trực giác là tích vô hướng giữa vector từ và vector ngữ cảnh, cộng các hệ số chặn, xấp xỉ log số lượt đồng xuất hiện với trọng số thích hợp. Ví dụ đếm trong cửa sổ một bước trên “phòng máy”, “phòng máy”, “phòng học” thì “phòng” đi với “máy” hai lượt và “học” một lượt. [Bài báo GloVe](https://aclanthology.org/D14-1162/)

### Tính độ giống cosine

Với hai vector khác không $u$ và $v$, cosine là $\cos(u,v)=(u\cdot v)/(\|u\|_2\|v\|_2)$. Tử là tổng tích từng chiều. Hai chuẩn ở mẫu là độ dài Euclid. Kết quả không có đơn vị, trong khoảng $[-1,1]$. Với $u=(1,0)$ và $v=(1,1)$, cosine bằng $1/(1\sqrt{2})\approx0{,}707$. Với $w=(0,1)$, cosine giữa $u$ và $w$ bằng 0. Vector $v$ đứng gần $u$ hơn theo cosine.

## 💻 Thực hành trên Colab

### Ô 1 – Tính cosine và liệt kê cặp ngữ cảnh

Dữ liệu tự tạo. Chạy ô này trước.

```python
from math import sqrt

def cosine(u, v):
    dot = sum(a * b for a, b in zip(u, v, strict=True))
    norm_product = sqrt(sum(a * a for a in u) * sum(b * b for b in v))
    if norm_product == 0:
        raise ValueError("Cosine cần hai vector khác không.")
    return dot / norm_product

print(round(cosine([1, 0], [1, 1]), 3))
tokens = "phòng máy sạch".split()
print([(tokens[1], tokens[i]) for i in (0, 2)])
```

```text
0.707
[('máy', 'phòng'), ('máy', 'sạch')]
```

### Ô 2 – Biểu diễn từ nguyên và n-gram ký tự

Chạy với PyTorch có sẵn trên Colab. Dùng hai bản Skip-gram minh họa. Bản Word2Vec chỉ dùng mục nguyên từ. Bản theo FastText dùng cả mục từ và các n-gram ký tự. Bài tự viết dùng bảng mảnh đã quan sát và lấy trung bình vector để dễ kiểm tra. FastText chuẩn có thể dùng bảng băm, tập mảnh và siêu tham số khác.

```python
import torch
from torch import nn

torch.set_num_threads(1)

sentences = [
    ["phòng_máy", "sạch", "rộng"],
    ["phòng_học", "sạch", "rộng"],
    ["phòng_máy", "sáng", "thoáng"],
    ["phòng_học", "sáng", "thoáng"],
    ["giao_diện", "đẹp", "dễ_dùng"],
    ["trang_web", "đẹp", "dễ_dùng"],
]

def features(word, use_subwords):
    tagged = f"<{word}>"
    parts = {("word", word)}
    if use_subwords:
        for n in (2, 3, 4):
            parts.update(
                ("char", tagged[i:i + n]) for i in range(len(tagged) - n + 1)
            )
    return sorted(parts)

print([part for kind, part in features("đẹp", True)
       if kind == "char" and len(part) == 3])
```

```text
['<đẹ', 'đẹp', 'ẹp>']
```

### Ô 3 – Fit cùng cặp ngữ cảnh, đổi cách biểu diễn

Chạy sau Ô 2. Dùng một token trước hoặc sau làm đích. Mẫu âm rút từ tần suất token lũy thừa 0,75, sau khi bỏ đích dương của cặp đang xét. Mỗi lượt cập nhật có 64 cặp dương và bốn đối chứng mỗi cặp. Seed 42 và một luồng CPU giúp đối chiếu, điểm láng giềng có thể đổi theo môi trường.

Tích vô hướng giữa vector trung tâm và vector đích tạo điểm $s$. Với cặp thật, loss là $-\ln\sigma(s)$, còn cặp âm dùng $-\ln\sigma(-s)$. $\sigma$ là sigmoid ở bài 2.3. Ví dụ $s=0$ cho xác suất $0{,}5$ và loss khoảng $0{,}693$ nat ở mỗi loại. Mô hình giảm tổng loss để đẩy điểm cặp thật lên và điểm cặp âm xuống.

```python
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

def fit_skipgram(corpus, use_subwords, steps=160):
    torch.manual_seed(42)
    words = sorted({word for row in corpus for word in row})
    word_ids = {word: i for i, word in enumerate(words)}
    pieces = sorted({p for w in words for p in features(w, use_subwords)})
    piece_ids = {piece: i for i, piece in enumerate(pieces, start=1)}

    def encode(word):
        ids = [piece_ids[p] for p in features(word, use_subwords)
               if p in piece_ids]
        if not ids:
            raise KeyError(word)
        return torch.tensor(ids, dtype=torch.long)

    features_by_word = pad_sequence(
        [encode(word) for word in words], batch_first=True
    )
    training_pairs = []
    for row in corpus:
        for left, right in zip(row, row[1:]):
            a, b = word_ids[left], word_ids[right]
            training_pairs.extend([(a, b), (b, a)])
    pairs = torch.tensor(training_pairs)
    noise = torch.bincount(pairs[:, 1], minlength=len(words)).float() ** 0.75

    # ID 0 dùng đệm, không tham gia trung bình các vector mảnh.
    inputs = nn.EmbeddingBag(len(pieces) + 1, 16, mode="mean", padding_idx=0)
    outputs = nn.Embedding(len(words), 16)
    optimizer = torch.optim.Adam([*inputs.parameters(), *outputs.parameters()],
                                 lr=0.02)
    for _ in range(steps):
        centers, positive = pairs[torch.randint(len(pairs), (64,))].T
        candidates = noise.expand(len(positive), -1).clone()
        candidates.scatter_(1, positive[:, None], 0)
        negative = torch.multinomial(candidates, 4, replacement=True)
        vector = inputs(features_by_word[centers])
        score_pos = (vector * outputs(positive)).sum(dim=-1)
        score_neg = (vector[:, None] * outputs(negative)).sum(dim=-1)
        loss = -(F.logsigmoid(score_pos) + F.logsigmoid(-score_neg).sum(1))
        optimizer.zero_grad()
        loss.mean().backward()
        optimizer.step()

    @torch.no_grad()
    def lookup(word):
        return inputs(encode(word).unsqueeze(0))[0]

    return word_ids, lookup

word_ids, word_vector = fit_skipgram(sentences, use_subwords=False)
fast_ids, fast_vector = fit_skipgram(sentences, use_subwords=True)
print(len(word_ids), len(fast_ids), tuple(fast_vector("đẹp").shape))
```

```text
10 10 (16,)
```

### Ô 4 – Đọc láng giềng và kiểm tra OOV

Chạy sau Ô 1 và Ô 3. Xếp hạng cùng danh sách ứng viên theo cosine. Kiểm tra riêng việc từ có mục đã học và có thể tổng hợp vector từ mảnh.

```python
def nearest(word, word_ids, vector, count=3):
    query = vector(word)
    candidates = [(other, cosine(query.tolist(), vector(other).tolist()))
                  for other in word_ids if other != word]
    ranked = sorted(candidates, key=lambda item: -item[1])
    return [(other, round(score, 3)) for other, score in ranked[:count]]

for name, ids, vector in [
    ("Word2Vec", word_ids, word_vector),
    ("kiểu FastText", fast_ids, fast_vector),
]:
    print(name, nearest("phòng_máy", ids, vector))

oov = "đẹppp"
print("Có mục riêng:", oov in word_ids, oov in fast_ids)
try:
    word_vector(oov)
except KeyError:
    print("Word2Vec: không tra được")
print("Kiểu FastText:", tuple(fast_vector(oov).shape))
print(nearest(oov, fast_ids, fast_vector, count=2))
```

```text
Word2Vec [('trang_web', 0.412), ('dễ_dùng', 0.243), ('phòng_học', 0.208)]
kiểu FastText [('phòng_học', 0.95), ('thoáng', 0.7), ('rộng', 0.69)]
Có mục riêng: False False
Word2Vec: không tra được
Kiểu FastText: (16,)
[('đẹp', 0.913), ('sáng', 0.407)]
```

Bản theo từ báo không tra được “đẹppp”. Bản theo mảnh tạo vector vì “đẹppp” chia sẻ mảnh với “đẹp”. Trong lần chạy mẫu, hai nhóm từ có phần chữ giống nhau lên gần nhau. Corpus có sáu câu, nên điểm cosine và thứ tự láng giềng có thể thay đổi theo seed, phiên bản hoặc dữ liệu.

## ⚠️ Lỗi thường gặp

- **Coi vector OOV là nghĩa đã học.** Vector có thể hình thành từ ít mảnh hữu ích. So nhiều lỗi gõ và các đối chứng khác nghĩa.
- **Trộn quy ước đơn vị.** Tra `phòng máy` trong từ vựng chỉ có `phòng_máy` sẽ cho câu hỏi khác. Giữ cách tách khi huấn luyện và sử dụng.
- **Diễn giải cosine như xác suất.** Cosine có thể âm. Đọc như độ gần hướng.
- **Chọn mô hình từ một cặp đẹp.** Báo nhiều từ, tần suất và các ca láng giềng khó hiểu.

## 🌍 Ứng dụng

- Tìm kiếm sản phẩm có thể mở rộng truy vấn bằng láng giềng đã kiểm tra.
- Giáo dục dùng các vector để thăm dò nhóm từ cùng xuất hiện trong khảo sát.
- Ứng dụng nhắn tin kiểm tra khả năng biểu diễn lỗi gõ với FastText.

## 📝 Tóm tắt

Học từ ngữ cảnh, tra vector và xếp hạng bằng cosine. Word2Vec tra mục từ, FastText có thêm mảnh ký tự, GloVe khai thác thống kê đồng xuất hiện.

```text
Corpus → cửa sổ → cặp dương và mẫu âm → Word2Vec
                    └─ thêm mảnh ký tự → FastText
       → bảng đồng xuất hiện → GloVe
Vector → cosine → láng giềng và kiểm tra lỗi
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Embedding tĩnh nghĩa là gì? A. Có cùng vector mục từ qua các câu · B. Cùng vector cho mọi từ · C. Chỉ dùng số 0 · D. Luôn dài 16
2. Skip-gram lấy gì dự đoán gì? A. Lớp đoán từ · B. Token giữa dự đoán token quanh · C. Token quanh đoán giữa · D. Cả test đoán train
3. FastText thêm đặc trưng nào? A. Mã lớp · B. Ngày · C. N-gram ký tự · D. Điểm F1
4. GloVe khai thác bảng nào? A. Bảng lỗi · B. Bảng lớp · C. Bảng thứ tự file · D. Đồng xuất hiện

**Vận dụng**

5. Cosine của (1,0) và (0,2)? A. 0 · B. 1 · C. 2 · D. -1
6. Shape bảng gồm 10 mục, mỗi vector dài 16? A. (16,10) · B. (10,16) · C. (10,) · D. (16,)
7. Tra từ ngoài từ vựng trong Word2Vec của bài? A. Dùng nhãn · B. Tự ghép ký tự · C. Báo KeyError · D. Luôn trả 0
8. Muốn kiểm tra một mục đã xuất hiện khi fit bản theo mảnh, xem gì? A. Tên mô hình · B. Độ dài vector · C. Có vector trả về · D. `fast_ids`

**Phân tích**

9. Cosine cao giữa “tốt” và “tệ” có thể do đâu? A. Cùng vị trí ngữ cảnh · B. Chúng luôn đồng nghĩa · C. Đổi seed thành nhãn · D. Các vector luôn 0
10. FastText trả vector OOV. Kết luận nào phù hợp? A. Chắc chắn hiểu từ · B. Cần đo láng giềng và nhiệm vụ thật · C. Từ đã có trong train · D. Vượt mọi mô hình

## 🛠️ Thực hành


1. **Cơ bản.** Tính cosine của `[2, 0]` và `[1, 1]`. Đổi chiều dài vector đầu rồi kiểm tra kết quả.
2. **Trung bình.** Dùng 500 câu đầu của [UIT-VSFC train](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) theo Ô 1 của [NLP1.8](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md). Fit lại hai mô hình và đo nhóm từ “giảng”, “học” và một lỗi gõ tự tạo. Gợi ý kiểm tra tần suất trước khi giải thích.
3. **Thử thách.** Thiết kế bài kiểm tra cho từ đa nghĩa. Đạt khi có hai ngữ cảnh đối lập, láng giềng, giới hạn biểu diễn tĩnh và cách chấm một phương án khác.

```python
# TODO 1: Dùng cosine để thử hai độ dài vector.
# TODO 2: Chuẩn bị corpus UIT-VSFC và in láng giềng.
# TODO 3: Ghi các câu cho mỗi nghĩa và mô tả phép kiểm tra.
target_word = "đường"
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Embedding tĩnh là gì? | Một vector cố định cho mỗi mục từ. |
| Skip-gram dùng gì? | Token trung tâm và các token lân cận. |
| Cosine đo gì? | Độ gần về hướng. |
| FastText làm gì với OOV? | Tổng hợp vector từ n-gram ký tự. |
| GloVe học từ gì? | Số đếm đồng xuất hiện. |

## 🚀 Sang bài sau

Nếu cùng từ có hai nghĩa, biểu diễn nào có thể thay đổi khi đọc thêm câu? [NLP2.3](bai_nlp2.03_rnn_lstm_seq2seq.md) cập nhật trạng thái từng bước.

## 🔒 Đáp án

### Trắc nghiệm

1. **A.** Vector cố định theo mục. B nhầm theo cả từ vựng, C và D là lựa chọn giá trị và kích thước.
2. **B.** Trung tâm làm đầu vào. C là CBOW, A và D dùng sai đơn vị.
3. **C.** FastText dùng mảnh ký tự. A, B và D thuộc dữ liệu hay đánh giá khác.
4. **D.** Bảng đếm ngữ cảnh trên corpus. A, B và C không ghi số lần hai từ đi cùng.
5. **A.** Tích vô hướng bằng 0. B và D ứng với cùng hoặc ngược hướng, C nằm ngoài khoảng.
6. **B.** Một hàng mỗi mục, một cột mỗi chiều. A đảo trục, C và D bỏ một trục.
7. **C.** Bảng tra thiếu mục. B là cơ chế FastText, A và D không phải hành vi.
8. **D.** Đây là bảng mục đã học. A và B không chứa mục, C có cả vector tổng hợp.
9. **A.** Hai từ đối lập có thể đi cùng mẫu câu. B suy diễn quá mức, C và D không giải thích kết quả.
10. **B.** Có vector chỉ là điều kiện để sử dụng. A, C và D không suy ra từ phép tra.

### Lời giải thực hành


1. Cosine bằng $2/(2\sqrt{2})=1/\sqrt{2}$. Tăng độ dài theo cùng hướng giữ nguyên kết quả.
2. Chạy dưới đây sau khi có `source` và Ô 1–4. Xem số đếm trước khi diễn giải láng giềng. “giảảng” không cần nằm trong vocab để bản theo mảnh xử lý.
3. Dùng “đường đông xe” và “thêm đường vào trà”. Vector tĩnh của “đường” giống nhau. Có thể chấm mô hình theo khả năng phân nhóm nghĩa trên các câu giữ riêng có nhãn.

```python
from collections import Counter

corpus = [s.lower().split() for s in source["train"]["sentence"][:500]]
counts = Counter(word for row in corpus for word in row)
for use_subwords in (False, True):
    vocab, vector = fit_skipgram(corpus, use_subwords)
    for word in ("giảng", "học", "giảảng"):
        try:
            neighbors = nearest(word, vocab, vector, count=2)
        except KeyError:
            neighbors = []
        print(use_subwords, word, counts[word], neighbors)
```
