# Bài NLP1.6 – Phân loại văn bản cổ điển

> **NLP1 · 2 buổi.** Buổi 1 tính điểm lớp và chạy mốc đa số. Buổi 2 so mô hình trên cùng validation.

## 🎯 Sau bài này bạn có thể

- Dựng mốc dự đoán lớp đa số từ train.
- Giải thích cách Multinomial Naive Bayes và Logistic Regression chấm một câu.
- Huấn luyện ba mô hình trên đúng cùng split.
- Đọc accuracy và Macro-F1 khi phân bố nhãn lệch.

## 🔗 Ôn nhanh

Bài 2.3 ôn Logistic Regression, bài 2.8 ôn Naive Bayes. NLP1.5 học TF-IDF và pipeline. NLP1.4 chốt split trước khi fit.

## 🧩 Dự đoán tất cả bằng một nhãn

Trong 10 phản hồi, 8 tích cực. Một bộ dự đoán luôn nói “tích cực” đúng 8 lần. Nhân viên muốn tìm câu phàn nàn. Hãy chỉ ra tác vụ nào bị bỏ sót dù accuracy cao.

## 💡 Trực giác

Mốc đa số đoán theo nhãn hay gặp. Naive Bayes xem từng mảnh bằng chứng hay xuất hiện ở nhóm nào rồi kết hợp chúng. Logistic Regression học trực tiếp trọng số để các câu thuộc lớp khác nhau nhận điểm khác nhau.

## 📖 Ba cách tính dự đoán

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Baseline | Mốc so sánh | Phương án đơn giản dùng làm điểm xuất phát. | Đoán nhãn phổ biến nhất của train. |
| Class prior | Xác suất tiên nghiệm của lớp | Tỉ lệ lớp trước khi đọc câu. | 8 trên 10 câu train là tích cực. |
| Multinomial Naive Bayes | Bayes ngây thơ đa thức | Cộng bằng chứng từ các đặc trưng không âm cho từng lớp. | Từ “khó” tăng bằng chứng cho lớp tiêu cực nếu hay gặp ở lớp đó. |
| Logistic Regression | Hồi quy logistic | Học trọng số đặc trưng để phân loại. | Bigram “không thích” có thể có trọng số cao ở lớp tiêu cực. |

### Naive Bayes và làm trơn

Với lớp $y$, $\pi_y$ là xác suất tiên nghiệm, $c_t$ là số lần token $t$ xuất hiện trong câu, $p(t\mid y)$ là xác suất token trong lớp. Bộ phân loại chọn lớp có điểm lớn nhất

$$
s_y=\ln\pi_y+\sum_t c_t\ln p(t\mid y).
$$

$s_y$ là điểm log không có đơn vị. Hai lớp có tiên nghiệm $1/2$. Với “rõ”, giả sử xác suất token là $3/5$ ở lớp tích cực và $1/5$ ở lớp tiêu cực. Câu chỉ có một token này cho hai điểm $\ln(0{,}3)$ và $\ln(0{,}1)$, nên chọn tích cực. Nếu trong lớp tích cực có 2 lượt “rõ”, 1 lượt “hay” và từ vựng chỉ có hai từ, **Laplace smoothing (làm trơn Laplace)** thêm một lượt giả cho mỗi từ. Xác suất “rõ” trở thành $(2+1)/(3+2)=3/5$. Khi dùng TF-IDF, đặc trưng vẫn không âm và mô hình có thể dùng chúng như trọng số, còn cách đọc “số lần xuất hiện” chỉ chính xác với BoW.

### Logistic Regression

Trong ví dụ nhị phân, điểm tuyến tính $z=b+\sum_j w_jx_j$ cộng hệ số chặn $b$ và tích giữa đặc trưng $x_j$ với trọng số đã học $w_j$. Nếu $b=-0{,}5$, $x_{\text{rõ}}=1$, $w_{\text{rõ}}=2$ và cột khác bằng 0, thì $z=1{,}5$. **Sigmoid (hàm chữ S)** đổi điểm không đơn vị thành xác suất ước lượng. $\sigma(z)=1/(1+e^{-z})$, với $e$ là cơ số log tự nhiên. $\sigma(1{,}5)\approx0{,}818$, hay 81,8%. Với nhiều lớp, có một điểm cho mỗi lớp. Mô hình nhiều lớp có thể dùng **softmax (hàm chuẩn hóa các điểm lớp thành xác suất)**. Với điểm $0,\ln 2,\ln 3$, lấy hàm mũ cho $1,2,3$ rồi chia tổng 6, được $1/6,2/6,3/6$.

### Một bảng đối chứng

Giữ chung train, validation và quy tắc chấm. Cho hai mô hình học cùng kiểu TF-IDF trong ví dụ để dễ so ảnh hưởng của bộ phân loại. Giữ test cho báo cáo cuối ở NLP1.8. Nếu muốn so TF-IDF với BoW, thay riêng cấu hình bộ biến đổi trong một lượt thử khác.

## 💻 Thực hành trên Colab

### Ô 1 – Tạo split và đo mốc đa số

Hai tập minh họa tự tạo. Chia cố định nên không cần seed. Có ba lớp. Dùng mã `neg`, `neu`, `pos`.

```python
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score

x_train = [
    "giảng rõ", "bài tập hay", "rất dễ hiểu", "tài liệu đầy đủ",
    "giảng khó hiểu", "thiếu bài tập", "lớp học tầng ba",
]
y_train = ["pos", "pos", "pos", "pos", "neg", "neg", "neu"]
x_val = [
    "giảng bài hay", "tài liệu rõ", "thiếu tài liệu",
    "bài tập khó hiểu", "lớp tầng ba",
]
y_val = ["pos", "pos", "neg", "neg", "neu"]
labels = ["neg", "neu", "pos"]

def scores(pred):
    return (
        round(accuracy_score(y_val, pred), 3),
        round(f1_score(y_val, pred, labels=labels,
                       average="macro", zero_division=0), 3),
    )

# Nhãn đa số được xác định từ train.
majority = Counter(y_train).most_common(1)[0][0]
print("đa số", scores([majority] * len(y_val)))
```

```text
đa số (0.4, 0.19)
```

### Ô 2 – So hai mô hình

Chạy sau Ô 1. Seed 42 ghi rõ cho mô hình có tham số này. Số liệu từ năm câu chỉ minh họa cách tính và có thể thay đổi khi đổi phiên bản hoặc dữ liệu.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

models = {
    "NB": MultinomialNB(alpha=1.0),
    "LR": LogisticRegression(max_iter=1000, random_state=42),
}

for name, classifier in models.items():
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), classifier)
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_val)
    print(name, pred.tolist(), scores(pred))
```

```text
NB ['pos', 'pos', 'pos', 'pos', 'pos'] (0.4, 0.19)
LR ['pos', 'pos', 'pos', 'pos', 'pos'] (0.4, 0.19)
```

Cột cuối in cặp `(accuracy, macro_f1)`. Cả hai mô hình đoán cùng lớp ở cả năm câu trong lần chạy mẫu. Train chỉ có một câu trung tính. Hãy đọc số mẫu theo lớp, rồi dùng bài thực hành với UIT-VSFC để xem khi nào hai mô hình vượt mốc đa số.

## ⚠️ Lỗi thường gặp

- **Mốc đa số lấy từ validation.** Lớp đoán đổi khi thay tập chấm. Tính lớp đa số từ train.
- **Đưa đặc trưng âm vào MultinomialNB.** Lỗi báo giá trị âm. Dùng BoW hoặc TF-IDF không âm.
- **Mỗi mô hình một split.** Điểm phản ánh cả độ khó của dữ liệu. Cố định các mã mẫu.
- **Dựa vào accuracy duy nhất.** Kết quả cao dù lớp hiếm bị bỏ sót. Đọc thêm F1, số mẫu và ma trận nhầm lẫn.

## 🌍 Ứng dụng

- Hỗ trợ khách hàng dùng mốc đơn giản để chấm bộ phân loại chủ đề.
- Giáo dục dùng mô hình tuyến tính để kiểm tra đặc trưng liên quan đến lỗi.
- Thư viện tổ chức tài liệu theo nhóm với mô hình chạy trên CPU.

## 📝 Tóm tắt

- Luôn có mốc đơn giản và cùng split.
- Naive Bayes ghép bằng chứng, Logistic Regression học biên phân loại.
- Giữ cùng biểu diễn nếu muốn so ảnh hưởng của bộ phân loại.

```text
Train → đa số / TF-IDF + NB / TF-IDF + LR
      → cùng validation → accuracy, Macro-F1 → đọc lỗi
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Mô hình đa số học từ đâu? A. Test · B. Train · C. Tên tập · D. Seed
2. Naive Bayes dùng tiên nghiệm gì? A. Tỉ lệ lớp train · B. Độ dài từ · C. Số vòng lặp · D. Tỉ lệ test
3. Logistic Regression học gì? A. Mã định danh · B. Số hàng · C. Trọng số đặc trưng · D. Mỗi câu test
4. Dạng đặc trưng hợp với MultinomialNB? A. Số âm tùy ý · B. Ngày tháng · C. Mã người · D. BoW hoặc TF-IDF không âm

**Vận dụng**

5. Train có 7 tích cực, 2 trung tính, 1 tiêu cực. Mốc đoán gì? A. Tích cực · B. Trung tính · C. Tiêu cực · D. Ngẫu nhiên đều
6. Ở ví dụ Naive Bayes, lớp nào thắng? A. Cả hai · B. Tích cực · C. Tiêu cực · D. Trung tính
7. Nếu `x_j` bằng 0, tích với trọng số bằng gì? A. 1 · B. Hệ số chặn · C. 0 · D. Bằng trọng số
8. Muốn so tác động của classifier, giữ gì? A. Chỉ seed · B. Chỉ tên thư viện · C. Số cột ngẫu nhiên · D. Split, thước đo và cấu hình biểu diễn

**Phân tích**

9. Accuracy cao, F1 trung tính bằng 0. Mở gì để tìm lỗi? A. Ma trận nhầm lẫn và số mẫu · B. Phiên bản trình duyệt · C. Tên file · D. Chỉ thời gian fit
10. Hai mô hình fit trên hai train khác nhau. Có thể quy điểm chênh cho thuật toán ngay không? A. Có nếu cùng ba lớp · B. Cần so lại trên điều kiện chung · C. Có nếu cùng CPU · D. Có nếu làm tròn

## 🛠️ Thực hành

1. **Cơ bản.** Tính accuracy mốc đa số bằng tay. Gợi ý đếm nhãn `pos` trong `y_val`.
2. **Trung bình.** Nạp [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) theo Ô 1 của [NLP1.8](bai_nlp1.08_project_phan_loai_cam_xuc.md), dùng split lọc của Ô 2. So ba mô hình theo Macro-F1. Gợi ý đọc `classification_report` nếu kết quả chênh.
3. **Thử thách.** So hai giá trị `alpha` của NB. Đạt khi nói rõ giả thuyết, yếu tố giữ cố định và căn cứ chọn dựa trên validation.

```python
# TODO 1: Đếm dự đoán đúng của mốc.
# TODO 2: Dựng bảng ba mô hình theo cùng dữ liệu.
# TODO 3: So alpha và ghi điểm theo lớp.
results = []
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Baseline đa số đoán gì? | Nhãn gặp nhiều nhất ở train. |
| NB kết hợp tín hiệu thế nào? | Cộng log tiên nghiệm và log bằng chứng. |
| Làm trơn Laplace làm gì? | Thêm lượt giả để tránh xác suất 0. |
| Logistic Regression học gì? | Trọng số đặc trưng và hệ số chặn. |
| Chọn mô hình từ tập nào? | Validation hoặc quy trình CV trên train. |

## 🚀 Sang bài sau

Một điểm trung bình có thể che nhiều lỗi ở câu có phủ định. Làm sao xem riêng nhóm đó? [NLP1.7](bai_nlp1.07_doc_loi_va_chon_nguong.md)

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Train cho quy tắc dự đoán. A giữ để chấm, C và D không chứa nhãn đã quan sát.
2. **A.** Tiên nghiệm dựa vào tỉ lệ lớp train. B thuộc chuỗi, C là cấu hình, D dùng sai tập.
3. **C.** Hàm học trọng số để chấm lớp. A và B không phải tham số, D là đầu vào giữ riêng.
4. **D.** Thuật toán dùng đặc trưng không âm. A vi phạm điều kiện, B và C không phải biểu diễn ở đây.
5. **A.** 7 là số lớn nhất. B, C ít hơn, D là mốc khác.
6. **B.** $\ln(0{,}3)>\ln(0{,}1)$. A sai vì điểm khác, C có điểm thấp, D không có trong ví dụ.
7. **C.** Nhân 0 cho 0. A sai phép tính, B là số cộng riêng, D chỉ đúng trong trường hợp đặc biệt.
8. **D.** Giữ điều kiện chấm và đặc trưng. A, B và C mỗi cách vẫn để thay các yếu tố quan trọng.
9. **A.** Xem lớp trung tính bị đoán thành lớp nào. B, C và D không chứa cặp nhãn.
10. **B.** Khác train là một yếu tố gây chênh. A, C và D không kiểm soát nó.

### Lời giải thực hành

1. Có hai câu `pos` trong năm câu, nên đúng $2/5=40\%$.
2. Chạy Ô 1–2 của NLP1.8 và chạy đoạn dưới sau Ô 2 của bài này. Đọc F1 bên cạnh accuracy và số mẫu mỗi lớp.
3. Ví dụ so `alpha=0.1` với `alpha=1.0`. Giữ bộ biến đổi và split, sắp theo Macro-F1 validation. Nếu hai mức ngang nhau, ghi tiêu chí phụ đã định, chẳng hạn F1 của lớp hiếm.

```python
from sklearn.dummy import DummyClassifier

x_train, y_train = parts["train"]["sentence"], parts["train"]["sentiment"]
x_val, y_val = (
    parts["validation"]["sentence"], parts["validation"]["sentiment"]
)
labels = [0, 1, 2]
for name, classifier in {"đa số": DummyClassifier(), **models}.items():
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), classifier)
    pipe.fit(x_train, y_train)
    print(name, scores(pipe.predict(x_val)))
```
