# Bài NLP2.1 – Mô hình ngôn ngữ n-gram và perplexity

> **NLP2 · 1 buổi.** Đếm bigram, tính điểm chuỗi rồi so hai mô hình trên cùng dữ liệu.

## 🎯 Sau bài này bạn có thể

- Tính xác suất token kế tiếp và xác suất của một câu hoàn chỉnh.
- Làm trơn cho cặp chưa gặp và xử lý token ngoài từ vựng.
- Tính perplexity và so unigram với bigram trong cùng điều kiện.

## 🔗 Ôn nhanh

NLP1.3 chọn đơn vị token, NLP1.4 chia tập, NLP1.5 tạo n-gram. Bài 1.8 ôn xác suất. Kiến thức nền cho cả NLP2 gồm bài 3.8–3.9 và 3.11–3.12.

## 🧩 Từ nào theo sau “chưa”?

Ô gợi ý nhập liệu đề xuất “tốt” cho “chưa”. Nếu câu đầy đủ là “bài chưa tốt”, hệ thống nên đánh giá cả câu ra sao? Ta cần một mô hình gán xác suất theo thứ tự đọc.

## 💡 Trực giác

Mỗi từ vừa đọc mở một trang sổ ghi những từ thường theo sau nó. Nếu sổ chưa có một cặp, ta vẫn dành một phần nhỏ khả năng cho cặp đó. Khi đọc một câu dài, ta kiểm tra mô hình có thường xuyên bất ngờ hay không.

## 📖 Từ số đếm sang xác suất

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Language model | Mô hình ngôn ngữ | Gán xác suất cho chuỗi qua các bước dự đoán token. | Đoán “tốt” sau “chưa”. |
| Context | Ngữ cảnh | Phần token được dùng để dự đoán bước tiếp theo. | Bigram dùng token ngay trước. |
| Add-one smoothing | Làm trơn cộng một | Thêm một lượt giả cho mỗi token đích. | Cặp chưa gặp vẫn có xác suất dương. |
| Perplexity (PPL) | Độ bối rối | Nghịch đảo trung bình nhân của xác suất các token thật. | Mỗi token thật có xác suất 1/4 thì PPL bằng 4. |
| Out-of-vocabulary token (OOV) | Token ngoài từ vựng | Token chưa có mục riêng trong từ vựng train. | Quy về `<unk>` ở lúc chấm. |

### Tính tay

Dùng train “bài tốt”, “bài tốt”, “bài chưa tốt”. Chèn `<s>` ở đầu và `</s>` ở cuối. Tập đích gồm `bài`, `tốt`, `chưa`, `</s>`, `<unk>`. `<s>` chỉ làm ngữ cảnh.

| Ngữ cảnh | Đích từng thấy | Tổng lượt |
|---|---|---:|
| `<s>` | `bài` × 3 | 3 |
| `bài` | `tốt` × 2, `chưa` × 1 | 3 |
| `chưa` | `tốt` × 1 | 1 |
| `tốt` | `</s>` × 3 | 3 |

Với ngữ cảnh $u$, đích $v$, số đếm $c(u,v)$, tổng lượt $c(u)$ và kích thước từ vựng đích $V$, dùng $P(v\mid u)=(c(u,v)+1)/(c(u)+V)$. Các số đếm có đơn vị lượt, xác suất không có đơn vị. Chẳng hạn $P(\text{tốt}\mid\text{bài})=(2+1)/(3+5)=3/8$. Với câu “bài tốt”, nhân $P(\text{bài}\mid\text{đầu})$, $P(\text{tốt}\mid\text{bài})$, $P(\text{cuối}\mid\text{tốt})$ để được $(4/8)(3/8)(4/8)=3/32$.

Với $N$ token được chấm và xác suất thật từng bước $p_i$, dùng

$$
\operatorname{PPL}=\exp\left(-\frac{1}{N}\sum_{i=1}^{N}\ln p_i\right).
$$

Log tự nhiên cho phép cộng thay vì nhân các số rất nhỏ. Ở đây $N=3$, gồm cả `</s>`. PPL là $(3/32)^{-1/3}\approx2{,}201$. So PPL trên cùng văn bản, cách tách, quy tắc `<unk>` và quy ước đếm đầu/cuối. Khi chấm nhiều câu, cộng log loss toàn bộ rồi chia tổng token.

## 💻 Thực hành trên Colab

### Ô 1 – Học phân bố từ train

Chạy trên train tự tạo, giữ các câu lặp để minh họa tần suất. `order=1` bỏ ngữ cảnh và `order=2` dùng một token trước.

```python
from collections import Counter
from math import exp, log

train = ["bài tốt", "bài tốt", "bài chưa tốt"]

def fit_ngram(sentences, order):
    vocab = {word for text in sentences for word in text.split()}
    vocab.update({"</s>", "<unk>"})
    pairs, contexts = Counter(), Counter()
    for text in sentences:
        tokens = ["<s>", *text.split(), "</s>"]
        for previous, target in zip(tokens, tokens[1:]):
            context = previous if order == 2 else ""
            pairs[context, target] += 1
            contexts[context] += 1
    return order, vocab, pairs, contexts

def probabilities(text, model):
    order, vocab, pairs, contexts = model
    # Ánh xạ token mới theo từ vựng đã chốt trên train.
    words = [w if w in vocab else "<unk>" for w in text.split()]
    tokens = ["<s>", *words, "</s>"]
    for previous, target in zip(tokens, tokens[1:]):
        context = previous if order == 2 else ""
        yield (pairs[context, target] + 1) / (contexts[context] + len(vocab))

bigram = fit_ngram(train, 2)
print(list(probabilities("bài tốt", bigram)))
```

```text
[0.5, 0.375, 0.5]
```

### Ô 2 – Đo perplexity trên cùng câu

Chạy sau Ô 1. Hai câu chấm tự tạo gồm một câu quen và một câu có token mới. Ví dụ tính tay ở trên dùng riêng câu đầu.

```python
def perplexity(sentences, model):
    total_loss = 0.0
    token_count = 0
    for text in sentences:
        for p in probabilities(text, model):
            total_loss -= log(p)
            token_count += 1
    if token_count == 0:
        raise ValueError("Cần ít nhất một câu để chấm.")
    return exp(total_loss / token_count), token_count

print(f"Câu tính tay: {perplexity(['bài tốt'], bigram)[0]:.3f}")
evaluation = ["bài tốt", "bài tuyệt"]
for order in (1, 2):
    ppl, count = perplexity(evaluation, fit_ngram(train, order))
    print(f"n={order}, PPL={ppl:.3f}, token={count}")
```

```text
Câu tính tay: 2.201
n=1, PPL=4.725, token=6
n=2, PPL=3.080, token=6
```

Điểm của hai mô hình có cùng mẫu số sáu token. Token “tuyệt” được ánh xạ sang `<unk>`.

## ⚠️ Lỗi thường gặp

- **Nhầm tần suất cả corpus với tần suất theo ngữ cảnh.** Kiểm tra tổng xác suất các đích của từng ngữ cảnh bằng 1.
- **Đếm `<s>` vào số token chấm.** Dùng nó làm ngữ cảnh đầu. Đếm `</s>` nhất quán ở mọi mô hình.
- **Lấy trung bình PPL theo câu.** Câu dài bị nhẹ trọng số. Gộp tổng log loss và số token trước.
- **Học từ vựng cả validation.** Token lạ biến mất khỏi thống kê. Chốt từ train rồi báo số OOV.

## 🌍 Ứng dụng

- Bàn phím gợi ý mảnh tiếp theo khi người dùng nhập.
- Hệ thống nhận dạng lời nói có thể dùng điểm chuỗi để xếp hạng ứng viên.
- Nhập liệu kho vận có thể dùng mô hình chuỗi ngắn làm mốc cho mã mô tả.

## 📝 Tóm tắt

Bigram đếm theo token trước, làm trơn để xử lý cặp mới, rồi cộng log loss trên các token thật. Chốt từ vựng và cách chấm trước khi so PPL.

```text
Train → từ vựng → đếm ngữ cảnh và đích → xác suất
Chuỗi chấm → ánh xạ OOV → cộng log loss → chia theo token → PPL
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Mô hình bigram dùng bao nhiêu token trước? A. 0 · B. 1 · C. 2 · D. Cả câu
2. Mẫu số cộng một là gì? A. Chỉ V · B. Số cặp khác nhau · C. Tổng lượt theo ngữ cảnh cộng V · D. Số lớp cảm xúc
3. Token nào chỉ làm ngữ cảnh trong bài? A. `<s>` · B. `</s>` · C. `<unk>` · D. `tốt`
4. PPL thấp hơn trên cùng dữ liệu cho biết gì? A. Nhiều lớp hơn · B. Train lớn hơn · C. Luôn sinh hay hơn · D. Log loss trung bình thấp hơn

**Vận dụng**

5. Cặp có hai lượt, ngữ cảnh có ba, V bằng năm. Xác suất? A. 2/3 · B. 3/8 · C. 2/8 · D. 3/5
6. Ba xác suất là 1/2, 1/2, 1/2. PPL bằng gì? A. 8 · B. 1/8 · C. 2 · D. 3
7. Khi chấm “bài tuyệt”, “tuyệt” được xử lý thế nào? A. Ánh xạ `<unk>` · B. Thêm vào train · C. Bỏ cả câu · D. Đổi thành `<s>`
8. Một câu có bốn token chữ. Bài này chấm bao nhiêu? A. 4 · B. 6 · C. 1 · D. 5

**Phân tích**

9. Hai tokenizer cho hai PPL. Muốn đối chiếu trực tiếp cần gì? A. Cùng ngôn ngữ là đủ · B. Chấm cùng đơn vị, cùng văn bản và quy ước · C. Cùng CPU · D. Cùng thời gian fit
10. Vì sao cộng log thay vì nhân hàng nghìn xác suất? A. Để đổi thứ tự · B. Để bỏ OOV · C. Để tránh tích rất nhỏ bị làm tròn về 0 · D. Để thay train

## 🛠️ Thực hành


1. **Cơ bản.** Tính PPL của “bài chưa tốt”. In xác suất từng bước rồi nhân và lấy nghịch đảo căn bậc bốn.
2. **Trung bình.** Dùng Ô 1 của [NLP1.8](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md) để nạp [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback). Fit trên 1.000 câu train đầu, chấm 200 câu validation đầu. Gợi ý giữ cùng hàm tách.
3. **Thử thách.** Đo ảnh hưởng của xử lý chữ hoa. Đạt khi có đối chứng cùng văn bản, cùng mẫu số, thống kê OOV và giải thích hướng thay đổi.

```python
sentence = "bài chưa tốt"
# TODO 1: In từng xác suất rồi tính PPL.
# TODO 2: Tạo train_small và val_small từ source.
# TODO 3: Ghi bảng PPL, số token và tỉ lệ OOV cho hai chính sách.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Ngữ cảnh bigram? | Một token trước. |
| Vì sao thêm `</s>`? | Để mô hình chấm khi nào câu kết thúc. |
| Làm trơn giúp gì? | Dành xác suất dương cho đích chưa thấy. |
| PPL dùng trung bình theo gì? | Token được chấm. |
| OOV xử lý bằng từ vựng nào? | Từ vựng đã chốt trên train. |

## 🚀 Sang bài sau

Mô hình đếm coi “tốt” và “hay” là hai mục độc lập. [NLP2.2](bai_nlp2.02_word2vec_fasttext_embedding.md) tìm cách đặt các token hay xuất hiện gần nhau vào một không gian vector.

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Bigram gồm một token trước và đích. A là unigram, C là trigram, D là ngữ cảnh dài hơn.
2. **C.** Mỗi token đích thêm một lượt. A thiếu số đếm, B đếm loại, D thuộc tác vụ khác.
3. **A.** `<s>` mở câu. B, C và D thuộc tập đích.
4. **D.** PPL tăng cùng log loss. A và B không suy ra, C cần đánh giá đầu ra riêng.
5. **B.** Cộng một vào tử và V vào mẫu. A thiếu làm trơn, C thiếu cộng tử, D thiếu tổng lượt.
6. **C.** Nghịch đảo trung bình nhân là 2. A và B dùng tích chưa lấy căn, D là số token.
7. **A.** Dùng từ vựng khóa. B dùng sai dữ liệu, C bỏ mẫu, D làm sai vai trò đầu chuỗi.
8. **D.** Tính bốn token và dấu cuối. A thiếu dấu cuối, B tính cả dấu đầu, C đếm theo câu.
9. **B.** Mẫu số và sự kiện dự đoán cần giống. A, C và D chưa kiểm soát điều này.
10. **C.** Cộng log bảo toàn quan hệ qua hàm mũ. A, B và D không phải tác dụng của log.

### Lời giải thực hành


1. Các xác suất theo thứ tự là $1/2,1/4,1/3,1/2$. Tích là $1/48$, PPL bằng $48^{1/4}\approx2{,}632$.
2. Chạy dưới đây sau khi có `source`, Ô 1 và Ô 2. Điểm phụ thuộc 1.000 câu chọn, nên báo kèm cách lấy mẫu.
3. Hạ chữ nhất quán trên train và validation. Tỉ lệ OOV bằng số token chữ không nằm trong từ vựng train chia tổng token chữ của validation. So điểm có chú thích thay đổi OOV vì một phần cải thiện có thể đến từ việc gộp biến thể.

```python
train_small = source["train"]["sentence"][:1000]
val_small = source["validation"]["sentence"][:200]
for order in (1, 2):
    model = fit_ngram(train_small, order)
    print(order, perplexity(val_small, model))
```
