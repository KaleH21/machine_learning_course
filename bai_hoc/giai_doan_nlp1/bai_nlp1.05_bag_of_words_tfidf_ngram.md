# Bài NLP1.5 – Bag of Words, TF-IDF và n-gram

> **NLP1 · 2 buổi.** Buổi 1 đếm và tính trọng số bằng tay. Buổi 2 ghép bộ biến đổi vào pipeline.

## 🎯 Sau bài này bạn có thể

- Lập ma trận đếm cho corpus nhỏ.
- Tính TF-IDF theo công thức làm trơn của scikit-learn.
- So n-gram âm tiết, từ và ký tự.
- Kiểm tra từ vựng chỉ được học từ train.

## 🔗 Ôn nhanh

NLP1.3 chọn đơn vị tách. NLP1.4 khóa split. Bài 2.17 ôn pipeline và cách kiểm tra chéo.

## 🧩 Hai câu có cùng túi từ

“Chưa tốt” và “tốt chưa?” có cùng hai tiếng sau khi bỏ dấu câu. Nếu chỉ đếm tiếng, cả hai câu cho cùng một hàng. Bạn cần thêm đặc trưng nào để mô hình thấy thứ tự?

## 💡 Trực giác

Túi từ giống kiểm hàng theo tên món. Đếm được số món nhưng quên thứ tự. N-gram giống chụp mỗi cặp món đặt cạnh nhau. TF-IDF giảm tương đối ảnh hưởng của món xuất hiện ở hầu hết các giỏ.

## 📖 Từ bảng đếm đến TF-IDF

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Bag of Words (BoW) | Túi từ | Đếm token theo cột từ vựng. | “tốt tốt” cho đếm 2 ở cột “tốt”. |
| Vocabulary | Từ vựng | Danh sách các đặc trưng mà bộ biến đổi đã học. | `["chưa", "tốt"]`. |
| N-gram | Cụm n đơn vị liên tiếp | Trượt một cửa sổ dài n phần tử. | Bigram của “chưa tốt” là “chưa tốt”. |
| TF-IDF | Tần suất từ nhân nghịch tần suất tài liệu | Cân trọng số đếm bằng độ hiếm theo tài liệu. | “chưa” được nhấn hơn “tốt” nếu chỉ có ở một câu. |
| Sparse matrix | Ma trận thưa | Lưu hiệu quả ma trận có nhiều số 0. | Một câu ngắn chỉ chạm vài cột trong hàng nghìn cột. |

### Tính tay trên hai câu

| Tài liệu | Cột “chưa” | Cột “tốt” |
|---|---:|---:|
| tốt tốt | 0 | 2 |
| chưa tốt | 1 | 1 |

Mỗi câu là một tài liệu $d$. Với token $t$, $c(t,d)$ là số lần xuất hiện, $N=2$ là số tài liệu train, $df(t)$ là số tài liệu train có chứa $t$. Dùng log tự nhiên $\ln$. Trọng số trước chuẩn hóa vector là

$$
w(t,d)=c(t,d)\left(1+\ln\frac{1+N}{1+df(t)}\right).
$$

Số đếm có đơn vị lượt, còn trọng số là điểm đặc trưng. Với “chưa”, $df=1$ nên IDF là $1+\ln(3/2)\approx1{,}405$. Với “tốt”, $df=2$ nên IDF là 1. Hàng “chưa tốt” có trọng số $[1{,}405,1]$. Khi dùng chuẩn hóa L2 mặc định, chia mỗi phần tử cho độ dài vector. Ví dụ hàng $[0,2]$ có độ dài $\sqrt{0^2+2^2}=2$, thành $[0,1]$. Ô tính tay giữ `norm=None` để so trực tiếp. [Tài liệu TfidfTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html)

### Chọn mức biểu diễn

- Âm tiết bigram giữ “chưa tốt” và “tốt chưa” ở cột khác nhau.
- Từ bigram trên “học_máy dễ_hiểu” tạo cụm “học_máy dễ_hiểu” nếu bộ tách từ ghép nhiều tiếng.
- Ký tự trigram của “tốt” là “tốt”. Nó cũng có thể xuất hiện trong “tốtt”. Thử nhiều độ dài để có đặc trưng hữu ích, rồi chọn bằng validation.
- `analyzer="word"` của scikit-learn gọi các mảnh khớp regex là token theo từ. Với câu tiếng Việt viết thông thường, chúng gần cách tách âm tiết của NLP1.3. `char` tạo cửa sổ ký tự có thể đi qua dấu cách; `char_wb` làm theo biên token phân cách bằng khoảng trắng.

## 💻 Thực hành trên Colab

### Ô 1 – Tính tay bằng Python

Đầu vào là hai câu tự tạo. Chạy trước để đối chiếu với thư viện.

```python
from collections import Counter
from math import log

train = ["tốt tốt", "chưa tốt"]
vocab = ["chưa", "tốt"]
counts = [Counter(text.split()) for text in train]
df = {term: sum(term in row for row in counts) for term in vocab}
idf = {term: 1 + log((1 + len(train)) / (1 + df[term])) for term in vocab}
print([[round(row[t] * idf[t], 3) for t in vocab] for row in counts])
```

```text
[[0.0, 2.0], [1.405, 1.0]]
```

### Ô 2 – So với thư viện

Chạy sau Ô 1. Cấu hình đưa cả token một ký tự vào từ vựng. Chỉ chuyển sang ma trận đặc vì ví dụ rất nhỏ.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

word_pattern = r"(?u)\b\w+\b"
vectorizer = TfidfVectorizer(token_pattern=word_pattern, norm=None)
matrix = vectorizer.fit_transform(train)
print(matrix.shape, vectorizer.get_feature_names_out().tolist())
print(matrix.toarray().round(3))
```

```text
(2, 2) ['chưa', 'tốt']
[[0.    2.   ]
 [1.405 1.   ]]
```

### Ô 3 – Giữ biên train trong pipeline

Chạy sau Ô 2. Dùng nhãn tự tạo cho hai câu và một câu mới chỉ chứa từ ngoài từ vựng. Câu mới biến thành hàng toàn 0.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(token_pattern=word_pattern, ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000)),
])
# fit học cả từ vựng, IDF và mô hình từ train.
pipe.fit(train, ["pos", "neg"])
features = pipe.named_steps["tfidf"]
print(features.get_feature_names_out().tolist())
print(features.transform(["tuyệt vời"]).nnz)
```

```text
['chưa', 'chưa tốt', 'tốt', 'tốt tốt']
0
```

## ⚠️ Lỗi thường gặp

- **Fit trước khi chia.** Từ chỉ xuất hiện ở test có trong từ vựng. Chia trước, fit pipeline trên train.
- **Đọc bigram như tách từ tiếng Việt hoàn chỉnh.** Tên đặc trưng có các tiếng đi liền nhau, kể cả nhóm tình cờ. Nếu cần từ ghép, chỉ định bộ tách.
- **Biến ma trận lớn thành mảng đặc.** Phiên chạy hết RAM. Xem `shape`, `nnz` và vài hàng thay vì đổi cả ma trận.

## 🌍 Ứng dụng

- Báo chí tìm từ nổi bật để hỗ trợ truy vấn.
- Hỗ trợ khách hàng dùng bigram để phân biệt “đã hoàn” với “chưa hoàn”.
- Tìm danh mục sản phẩm dùng n-gram ký tự cho lỗi gõ.

## 📝 Tóm tắt

Đếm theo cột từ vựng, nhân IDF và có thể chuẩn hóa từng hàng. N-gram thêm thứ tự cục bộ. Fit bộ biến đổi trong pipeline trên train.

```text
Train → đơn vị → n-gram → học cột và IDF → fit mô hình
Câu mới ────────────────→ dùng lại cột và IDF → dự đoán
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Cột BoW là gì? A. Ngày · B. Token trong từ vựng · C. Nhãn · D. Mã người
2. Bigram có bao nhiêu đơn vị? A. 0 · B. 1 · C. 2 · D. 3
3. $df(t)$ đếm gì? A. Tài liệu có t · B. Tổng lượt t · C. Số lớp · D. Số nhóm
4. Tại sao dùng ma trận thưa? A. Đổi nhãn · B. Chia tập · C. Giữ thứ tự · D. Lưu hiệu quả nhiều phần tử 0

**Vận dụng**

5. “tốt tốt” đếm “tốt” bao nhiêu lần? A. 0 · B. 2 · C. 1 · D. 3
6. Bigram của “chưa tốt lắm”? A. “chưa lắm” · B. Chỉ “tốt” · C. “chưa tốt”, “tốt lắm” · D. Cả câu là một trigram
7. Câu mới chỉ có token ngoài từ vựng. Số phần tử khác 0? A. 0 · B. 1 · C. 2 · D. Bằng số hàng train
8. $[0,2]$ chuẩn hóa L2 thành gì? A. $[0,2]$ · B. $[1,2]$ · C. $[0,4]$ · D. $[0,1]$

**Phân tích**

9. Dùng `fit_transform(validation)` với cùng bộ biến đổi gây gì? A. Luôn giữ cột · B. Học lại cột và trọng số · C. Chỉ dự đoán · D. Chỉ thay nhãn
10. Muốn giữ thứ tự của “chưa tốt” và “tốt chưa”, thử gì? A. Đếm độ dài · B. BoW unigram · C. Bigram token · D. Thay seed

## 🛠️ Thực hành

1. **Cơ bản.** Thêm “chưa chưa” vào train. Tính lại $df$, IDF và hàng mới, rồi chạy lại Ô 1–2.
2. **Trung bình.** Lấy 500 câu đầu của [UIT-VSFC train](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) theo Ô 1 của [NLP1.8](bai_nlp1.08_project_phan_loai_cam_xuc.md). So `shape` và `nnz` giữa bigram âm tiết và trigram ký tự. Gợi ý dùng hai bộ biến đổi độc lập.
3. **Thử thách.** Thiết kế ca phân biệt biểu diễn từ ghép và âm tiết. Đạt khi chỉ ra cột tạo ra, thứ tự nào biến mất và điều kiện khiến so sánh công bằng.

```python
# TODO 1: Thêm câu rồi cập nhật N và df.
# TODO 2: Fit hai bộ biến đổi trên cùng 500 câu train.
# TODO 3: Chuẩn bị dữ liệu cặp và giải thích cột.
pair = ["học máy dễ hiểu", "máy học dễ hiểu"]
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| BoW giữ gì? | Số lần xuất hiện của token. |
| DF đếm gì? | Số tài liệu chứa token. |
| Bigram giúp gì? | Giữ thứ tự cục bộ hai đơn vị. |
| `nnz` là gì? | Số phần tử lưu khác 0 trong ma trận đặc trưng ở đây. |
| Fit TF-IDF ở đâu? | Trong train hoặc train của từng fold. |

## 🚀 Sang bài sau

Cùng ma trận văn bản, mô hình dựa trên đếm và mô hình tuyến tính chọn nhãn khác nhau thế nào? [NLP1.6](bai_nlp1.06_phan_loai_van_ban_co_dien.md)

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Cột là đặc trưng token. A và D là siêu dữ liệu, C là đích.
2. **C.** “Bi” là hai. A rỗng, B là unigram, D là trigram.
3. **A.** Mỗi tài liệu đóng góp tối đa một. B đếm lượt, C và D là cột thống kê khác.
4. **D.** Ma trận thưa tránh lưu hàng loạt số 0. A, B và C không phải mục đích lưu trữ.
5. **B.** Có hai lượt. C là số tài liệu chứa từ, A và D sai số đếm.
6. **C.** Hai cửa sổ kế tiếp. A bỏ tiếng giữa, B là unigram, D dùng ba tiếng.
7. **A.** Không khớp cột nào. B, C và D không suy ra từ số từ mới hay số hàng.
8. **D.** Chia cả hai phần tử cho 2. A chưa chia, B đổi phần tử 0, C nhân 2.
9. **B.** Fit lần nữa thay trạng thái đã học. A chưa chắc đúng, C dùng `predict`, D thuộc nhãn.
10. **C.** Hai thứ tự tạo hai cột. A và B giống nhau cho hai câu, D không đổi biểu diễn.

### Lời giải thực hành

1. Với $N=3$, cả hai token có $df=2$, IDF bằng $1+\ln(4/3)\approx1{,}288$. Hàng “chưa chưa” có trọng số khoảng $[2{,}575,0]$.
2. Chạy đoạn sau khi có `source`. Số cột phụ thuộc đơn vị và dữ liệu đầu vào.
3. Ghép `học_máy`, `dễ_hiểu` theo cùng từ điển cố định. “học máy dễ hiểu” có bigram `học_máy dễ_hiểu`. Dạng âm tiết có “học máy”, “máy dễ”, “dễ hiểu”. Giữ cùng split và bộ phân loại khi so.

```python
texts = source["train"]["sentence"][:500]
for analyzer, span in [("word", (2, 2)), ("char", (3, 3))]:
    matrix = TfidfVectorizer(
        analyzer=analyzer, ngram_range=span
    ).fit_transform(texts)
    print(analyzer, matrix.shape, matrix.nnz)
```
