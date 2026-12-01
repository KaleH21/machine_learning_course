# Bài NLP1.8 – Project NLP-1 – Phân loại cảm xúc phản hồi tiếng Việt

> **NLP1 · 3 buổi.** Dùng một notebook Colab và chạy các ô theo thứ tự.

## 🎯 Sau bài này bạn có thể

- Tạo split có thể chạy lại từ một phiên bản dữ liệu cố định.
- So mốc đa số, Naive Bayes và Logistic Regression trên cùng validation.
- Khóa mô hình rồi báo kết quả test, phân tích theo lớp và kiểu câu.
- Nộp notebook, bảng split và báo cáo đủ để người khác kiểm tra.

## 🔗 Ôn nhanh

NLP1.1–NLP1.4 chuẩn bị dữ liệu. NLP1.5–NLP1.6 dựng pipeline. NLP1.7 đo F1 và đọc lỗi. Dùng Colab với CPU.

## 🧩 Đề bài và trực giác

Phòng đào tạo cần sàng lọc câu khảo sát theo ba nhãn cảm xúc. Mỗi câu vào giống một phiếu. Bạn so ba cách đọc trên một chồng phiếu thử, chọn cách phù hợp rồi mở chồng phiếu chấm cuối. Hồ sơ phải cho người chấm biết mỗi phiếu đến từ chồng nào.

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Split manifest | Bảng phân tập | Liệt kê mã và trạng thái của mẫu theo từng tập. | `validation:42` đã bỏ vì trùng train. |
| Reproducibility | Khả năng tái lập | Chạy lại với cùng phiên bản và cấu hình để kiểm tra kết quả. | Dùng cùng commit dữ liệu và seed 42. |
| Error analysis | Phân tích lỗi | Đọc câu sai để tìm kiểu lỗi có thể kiểm tra được. | “chưa” bị bỏ qua trong dự đoán. |
| Holdout test | Tập chấm giữ riêng | Dữ liệu được chấm sau khi chọn cấu hình. | Khóa lựa chọn trước khi dự đoán test. |

## Buổi 1 – Đặc tả và khóa dữ liệu

### Đầu vào, nhãn và nguồn

Dùng UIT-VSFC do nhóm UIT NLP công bố. Nguồn chứa một câu mỗi hàng và hai trường `sentiment`, `topic`. Chỉ `sentence` được đưa vào bộ biến đổi. Đích là `sentiment` với `0` tiêu cực, `1` trung tính, `2` tích cực. `topic` dùng khi phân tích mở rộng. Thẻ dữ liệu ghi giấy phép `unknown`. Ghi nguồn và điều kiện sử dụng trong báo cáo, dùng mã mẫu và diễn giải đã che định danh khi chia sẻ ví dụ. [Thẻ dữ liệu UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) · [Công bố của nhóm UIT NLP](https://nlp.uit.edu.vn/datasets/)

Giữ ranh giới ba tập công bố. Dùng khóa NFC, chữ thường và khoảng trắng để phát hiện mẫu trùng. Giữ dòng đầu tiên cho mỗi khóa, ưu tiên train rồi validation rồi test. Nếu khóa có nhãn mâu thuẫn trong train, loại các bản train của khóa đó để tránh dạy nhãn tùy tiện. Khóa đó vẫn được dành cho train khi lọc, nên mọi bản ở validation và test cũng bị loại. Chính sách tạo **split UIT-VSFC đã lọc**. Khi so với kết quả công bố, cần chạy riêng trên đúng split và thước đo của công bố. Bản tải chỉ có câu và nhãn nên chưa kiểm tra được giao tác giả, tài liệu hay học kỳ. Lọc trùng chính xác cũng có thể để lại mẫu gần trùng.

### Cài thư viện trên Colab

Chạy ô cài riêng nếu môi trường chưa có các gói. Dùng cùng phiên bản với báo cáo nếu muốn tái lập từng chữ số.

```python
%pip install scikit-learn pyarrow
```

### Ô 1 – Nạp đúng phiên bản và kiểm tra số dòng

Chạy sau khi môi trường có PyArrow. Tải từng tệp [Parquet tại commit cố định](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback/tree/2d76906157232f87e9883fa37ebfc91ffdee1f83/default). `source` là từ điển các tập, mỗi tập chứa danh sách theo cột. Để làm bài tập trung bình ở NLP1.1–NLP1.5, dừng ở đây.

```python
from io import BytesIO
from urllib.request import urlopen

import pyarrow.parquet as pq

dataset = "uitnlp/vietnamese_students_feedback"
revision = "2d76906157232f87e9883fa37ebfc91ffdee1f83"
root = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}"
splits = ("train", "validation", "test")
source = {}
for split in splits:
    # Đọc bản Parquet để dùng trực tiếp ba cột gốc.
    with urlopen(f"{root}/default/{split}/0000.parquet", timeout=60) as data:
        source[split] = pq.read_table(BytesIO(data.read())).to_pydict()
    print(split, len(source[split]["sentence"]))
```

```text
train 11426
validation 1583
test 3166
```

### Ô 2 – Kiểm tra trùng và lưu bảng phân tập

Chạy sau Ô 1. Mã mẫu là tên tập gốc và chỉ số hàng tính từ 0. Văn bản gốc nằm trong `source`, còn `parts` chứa NFC và khoảng trắng đã gộp để đưa vào mô hình.

```python
import csv
from collections import Counter, defaultdict
from unicodedata import normalize

def clean(text):
    return " ".join(normalize("NFC", text).split())

def key(text):
    return clean(text).lower()

train_labels = defaultdict(set)
for text, label in zip(source["train"]["sentence"],
                       source["train"]["sentiment"], strict=True):
    train_labels[key(text)].add(label)

parts = {}
ledger = []
seen = set()
for split in splits:
    data = source[split]
    part = {"id": [], "sentence": [], "sentiment": []}
    reasons = Counter()
    for i, (text, label) in enumerate(
        zip(data["sentence"], data["sentiment"], strict=True)
    ):
        sample_id = f"{split}:{i}"
        text_key = key(text)
        if not text_key:
            status = "blank"
        elif len(train_labels.get(text_key, ())) > 1:
            status = "train_conflict"
        elif text_key in seen:
            status = "duplicate"
        else:
            status = "kept"
            seen.add(text_key)
            part["id"].append(sample_id)
            part["sentence"].append(clean(text))
            part["sentiment"].append(label)
        ledger.append((sample_id, split, status))
        reasons[status] += 1

    parts[split] = part
    assert set(part["sentiment"]) == {0, 1, 2}
    print(split, dict(sorted(reasons.items())))

kept_keys = [
    key(text) for part in parts.values() for text in part["sentence"]
]
assert len(kept_keys) == len(set(kept_keys))
with open("split_manifest.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["id", "source_split", "status"])
    writer.writerows(ledger)
```

```text
train {'kept': 11424, 'train_conflict': 2}
validation {'kept': 1583}
test {'kept': 3166}
```

Đọc cột `status` để biết tại sao dòng bị bỏ. Bảng có 16.175 mã, mỗi dòng ghi mã, tập và trạng thái. Trong lần chạy trên commit đã chốt, hai dòng cùng khóa và khác nhãn bị loại khỏi train. Không thấy giao khóa chính xác giữa các tập. Có thể kiểm tra thêm cặp gần trùng trên train theo NLP1.4 và ghi phạm vi kiểm tra.

## Buổi 2 – Huấn luyện và chọn bằng validation

### Ô 3 – Fit ba baseline và so điểm

Chạy sau Ô 2. Naive Bayes và Logistic Regression dùng cùng TF-IDF unigram và bigram. Hai đơn vị ở đây là các token regex, thường gần âm tiết tiếng Việt. Các dấu câu và emoji bị tokenizer bỏ trong cấu hình này. Báo hạn chế đó khi đọc lỗi. Bộ đa số chỉ học tần suất nhãn train.

```python
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

seed = 42
labels = [0, 1, 2]
names = ["negative", "neutral", "positive"]

def tfidf():
    return TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), min_df=2
    )

models = {
    "majority": DummyClassifier(strategy="most_frequent"),
    "naive_bayes": make_pipeline(tfidf(), MultinomialNB(alpha=1.0)),
    "logistic": make_pipeline(
        tfidf(), LogisticRegression(max_iter=1000, random_state=seed)
    ),
}
train, validation = parts["train"], parts["validation"]
y_val = validation["sentiment"]
validation_scores = {}

for name, model in models.items():
    model.fit(train["sentence"], train["sentiment"])
    prediction = model.predict(validation["sentence"])
    macro = f1_score(y_val, prediction, labels=labels, average="macro",
                     zero_division=0)
    validation_scores[name] = float(macro)
    print(name, f"accuracy={accuracy_score(y_val, prediction):.3f}",
          f"macro_f1={macro:.3f}")
```

```text
majority accuracy=0.509 macro_f1=0.225
naive_bayes accuracy=0.873 macro_f1=0.596
logistic accuracy=0.909 macro_f1=0.690
```

Đầu ra mẫu được chạy trên CPU với Python 3.13, scikit-learn 1.6.1 và PyArrow 20.0.0. Phiên bản khác có thể làm thay đổi vài dự đoán. Điểm nằm trong khoảng 0–1. Ví dụ F1 từng lớp là 0,7, 0,1 và 0,8, thì Macro-F1 là $(0{,}7+0{,}1+0{,}8)/3\approx0{,}533$. Mốc đa số có F1 bằng 0 ở hai lớp mà nó không dự đoán.

### Ô 4 – Lưu lựa chọn trước khi mở test

Chạy sau Ô 3. Chọn Macro-F1 lớn nhất, nếu bằng nhau ưu tiên tên theo thứ tự chữ cái. Giữ mô hình đã fit trên train. Đồ án dùng nhãn có điểm cao nhất cho mọi câu. Nếu làm phần mở rộng có bước đọc lại, khóa thêm ngưỡng trên validation trước Ô 5.

```python
import json
from pathlib import Path

winner = min(validation_scores, key=lambda name: (-validation_scores[name],
                                                  name))
settings = {
    "dataset": dataset,
    "revision": revision,
    "split_policy": "nfc-lower-space-train-first-v1",
    "sklearn": sklearn.__version__,
    "seed": seed,
    "winner": winner,
    "validation_macro_f1": validation_scores,
}
Path("run_config.json").write_text(
    json.dumps(settings, indent=2) + "\n", encoding="utf-8"
)
print("Mô hình đã khóa:", winner)
```

```text
Mô hình đã khóa: logistic
```

## Buổi 3 – Chấm test và đọc lỗi

### Ô 5 – Đánh giá phương án đã khóa

Chạy sau Ô 4. Báo accuracy, Macro-F1 và từng lớp. Ma trận dùng hàng thật, cột đoán theo thứ tự `0, 1, 2`.

```python
from sklearn.metrics import classification_report, confusion_matrix

test = parts["test"]
y_test = test["sentiment"]
p_test = models[winner].predict(test["sentence"])
matrix = confusion_matrix(y_test, p_test, labels=labels)

report = classification_report(
    y_test, p_test, labels=labels, target_names=names,
    zero_division=0, output_dict=True,
)
result = {
    "split": "UIT-VSFC filtered test",
    "n": len(y_test),
    "model": winner,
    "confusion_matrix": matrix.tolist(),
    "classification_report": report,
}
Path("test_results.json").write_text(
    json.dumps(result, indent=2) + "\n", encoding="utf-8"
)
print(matrix)
print(f"Accuracy: {report['accuracy']:.3f}")
print(f"Macro-F1: {report['macro avg']['f1-score']:.3f}")
```

```text
[[1366    2   41]
 [  93   11   63]
 [ 145    4 1441]]
Accuracy: 0.890
Macro-F1: 0.649
```

Mô hình nhận đúng 11 trên 167 câu trung tính. F1 của lớp này xấp xỉ 0,120. Hãy đọc các câu trung tính bị đoán là tiêu cực và tích cực để tìm các kiểu lỗi khác nhau.

### Ô 6 – Đo lát cắt và lấy mã câu cần đọc

Chạy sau Ô 5. Nhóm “không phát hiện dấu” có thể chứa từ tiếng Anh hoặc ký hiệu, còn `chua` có thể là “chua” hoặc “chưa”. Kiểm tra thủ công trước khi diễn giải.

```python
import re
import unicodedata as ud

def has_marks(text):
    return "đ" in text.lower() or any(
        ud.combining(c) for c in ud.normalize("NFD", text)
    )

def has_negation(text):
    return bool(re.search(r"\b(không|khong|chưa|chua|chẳng|chang|ko)\b",
                          text.lower()))

for group, rule in [
    ("có dấu", has_marks),
    ("không phát hiện dấu", lambda text: not has_marks(text)),
    ("có phủ định", has_negation),
]:
    ids = [i for i, text in enumerate(test["sentence"]) if rule(text)]
    hits = sum(y_test[i] == p_test[i] for i in ids)
    print(group, f"đúng/tổng={hits}/{len(ids)}")

for actual in labels:
    misses = [
        (sample_id, int(guess))
        for sample_id, truth, guess in zip(test["id"], y_test, p_test)
        if truth == actual and truth != guess
    ]
    print("Nhãn thật:", actual, "mã sai và nhãn đoán:", misses[:5])
```

Lần chạy mẫu đạt 2/4 ở nhóm không phát hiện dấu và 581/648 ở nhóm có từ khóa phủ định. Bốn câu là quá ít để kết luận về chất lượng trên phản hồi tiếng Việt không dấu.

Chọn tối thiểu 10 ca sai, ưu tiên đọc nhiều lớp và các lát cắt có lỗi. Nếu có ít hơn 10 lỗi, đọc tất cả. Dùng chỉ số trong mã để tìm câu gốc trong `source["test"]["sentence"]`. Ghi mã, nhãn thật, nhãn đoán, giả thuyết và cách kiểm tra trên train hoặc validation. Các lỗi test chỉ dùng để báo cáo ở vòng này. Khi thay mô hình dựa trên chúng, dùng một tập đánh giá độc lập mới.

### Hồ sơ nộp và cách chấm

| Thành phần | Điểm | Dấu hiệu hoàn thành |
|---|---:|---|
| Đặc tả và nguồn | 2 | Đơn vị, tập nhãn, phiên bản, điều kiện sử dụng, phạm vi. |
| Notebook và split | 3 | Chạy đúng thứ tự, có thống kê loại và `split_manifest.csv`. |
| So sánh và kết quả | 3 | Ba baseline chung validation, cấu hình đã khóa, báo cáo test đủ lớp. |
| Phân tích lỗi | 2 | Số mẫu của từng lát cắt, lỗi cụ thể, giả thuyết và giới hạn. |

Nộp notebook `.ipynb`, `split_manifest.csv`, `run_config.json`, `test_results.json` và báo cáo ngắn. Ghi phiên bản Python, PyArrow và tài nguyên thực tế. Báo cáo bảng validation, test, lỗi và giới hạn trên 1–2 trang là đủ.

## ⚠️ Lỗi thường gặp

- **Ghi điểm đã lọc dưới tên test gốc.** Số mẫu khác số dòng công bố. Ghi tên split và bảng lọc.
- **Đưa `topic` vào đặc trưng.** Mô hình phụ thuộc nhãn chỉ có khi gán thủ công. Chỉ dùng câu trong pipeline.
- **Dùng chung `TfidfVectorizer` đã fit cho validation hoặc test bằng `fit_transform`.** Từ vựng thay đổi. Gọi `predict` trên pipeline đã fit.
- **Chỉ nêu điểm chung.** F1 lớp trung tính hoặc lỗi phủ định khó thấy. Báo theo lớp và nhóm con.

## 🌍 Ứng dụng

- Giáo dục dùng kết quả để chọn phản hồi cần đọc.
- Bán lẻ so cảm xúc trên kênh đánh giá và kênh chăm sóc khách hàng.
- Vận tải phân tích phản hồi không dấu trong tin nhắn ngắn.

## 📝 Tóm tắt

Chốt mục tiêu, phiên bản và split. Fit trên train, chọn trên validation, chấm trên test. Ghi lỗi và số mẫu để người khác kiểm tra.

```text
UIT-VSFC → nguồn và nhãn → kiểm tra trùng → bảng split
       → baseline train → so validation → khóa
       → test → ma trận, lát cắt, hồ sơ nộp
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Đích chính? A. `topic` · B. `sentiment` · C. `sentence` · D. `id`
2. Manifest dùng để làm gì? A. Học dấu · B. In văn bản · C. Truy vết mẫu và split · D. Lấy GPU
3. Mốc đa số học từ đâu? A. Train · B. Test · C. Validation · D. Topic
4. Báo kết quả chốt trên tập nào? A. Từ vựng · B. Train · C. Toàn bộ gộp · D. Test giữ riêng

**Vận dụng**

5. Một câu lặp ở train và validation, nhãn train nhất quán. Giữ ở đâu? A. Cả hai · B. Train · C. Validation · D. Test
6. Validation Macro-F1 của ba mô hình là 0,22, 0,70 và 0,72. Theo tiêu chí bài, chọn mức nào? A. 0,22 · B. 0,70 · C. 0,72 · D. Trung bình ba mức
7. Cần truy văn bản gốc từ `test:42`. Truy ở đâu? A. `source["test"]["sentence"][42]` · B. Hàng 42 của mọi tập · C. GPU · D. IDF
8. Nhóm không dấu có 15 đúng trên 20 câu. Accuracy nhóm? A. 20% · B. 25% · C. 80% · D. 75%

**Phân tích**

9. Test đã lọc có Macro-F1 cao hơn một nghiên cứu dùng test gốc. Kết luận nào có căn cứ? A. Đồ án thắng · B. Cần cùng tập và cách chấm để đối chiếu · C. Cùng tên dataset là đủ · D. Điểm cao do seed
10. Nhóm phủ định nhiều lỗi. Bước nào giúp kiểm tra giả thuyết? A. Xóa phủ định · B. Đổi nhãn test · C. Đọc cặp nhãn, kiểm tra ca tương tự trên validation · D. Chọn ngưỡng mới rồi báo lại cùng test

## 🛠️ Thực hành

1. **Cơ bản.** Dùng `Counter` kiểm tra số nhãn trước và sau lọc của train. Đối chiếu số chênh với manifest.
2. **Trung bình.** Trên [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback), so TF-IDF ký tự với TF-IDF âm tiết, dùng cùng Logistic Regression và validation. Gợi ý đổi riêng analyzer và khoảng n-gram rồi ghi số cột.
3. **Thử thách.** Thiết kế thử nghiệm tiếp theo cho nhóm thiếu dấu hoặc phủ định. Đạt khi có giả thuyết kiểm chứng được, tiêu chí lựa chọn và quy trình chấm mới nếu đã dùng lỗi test để thiết kế.

```python
# TODO 1: In thống kê nhãn train gốc và đã lọc.
# TODO 2: Fit cấu hình ký tự trên train, so ngay trên validation.
# TODO 3: Viết giả thuyết và điều kiện chấp nhận.
experiment = {"representation": None, "metric": "macro_f1"}
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Dữ liệu nào cho mô hình học? | Train đã khóa. |
| Khi nào khóa mô hình? | Sau điểm validation và trước dự đoán test. |
| Vì sao lưu mã hàng gốc? | Truy được câu và lần lọc. |
| Macro-F1 có ý nghĩa gì? | Trung bình đều F1 từng lớp. |
| Vì sao ghi support nhóm lỗi? | Đọc điểm trong bối cảnh số mẫu. |

## 🚀 Sang NLP2

Giữ lại split, cấu hình và kết quả đối chứng. Sang [NLP2.1](../giai_doan_nlp2/bai_nlp2.01_mo_hinh_ngon_ngu_ngram.md), bạn sẽ dùng số đếm n-gram để dự đoán token tiếp theo trong một câu phản hồi.

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Đây là nhãn cảm xúc. A là tác vụ khác, C là đầu vào, D để truy vết.
2. **C.** Manifest cho biết hàng thuộc tập nào và có được giữ không. A, B và D là việc khác.
3. **A.** Mốc lấy tần suất lớp train. B và C dùng để chấm hoặc chọn. D là nhãn chủ đề.
4. **D.** Test giữ riêng để chấm. B đã fit, C trộn vai trò, A là đặc trưng.
5. **B.** Thứ tự ưu tiên giữ train. A gây giao, C đổi ưu tiên, D chuyển mẫu tùy tiện.
6. **C.** 0,72 là lớn nhất. A và B thấp hơn, D không phải điểm một mô hình.
7. **A.** Mã ghi chỉ số gốc tính từ 0. B bỏ tên tập, C và D không chứa hàng.
8. **D.** $15/20=75\%$. B là phần sai, A và C sai phép chia.
9. **B.** Cần cùng mẫu và thước đo. A quy kết quá sớm, C bỏ khác biệt split, D chưa có đối chứng.
10. **C.** Kiểm tra trên dữ liệu phát triển cho bước tiếp theo. A xóa tín hiệu, B sửa chuẩn tùy tiện, D dùng lại test để chọn.

### Lời giải thực hành

1. Chạy hai dòng đếm ở dưới sau Ô 3. Tổng từng bảng bằng số hàng trước và sau. Số chênh đúng bằng số train có trạng thái khác `kept`.
2. Chạy phần còn lại trên validation. Nếu chỉ thử sau khi đã đọc test, dùng kết quả để phát triển vòng sau. Chọn lại trên validation và lên tập chấm mới.
3. Ví dụ “char n-gram tăng F1 lớp tiêu cực trên câu không dấu”. Đặt trước mức cải thiện, số mẫu tối thiểu và cách thu tập đánh giá mới. Báo cả Macro-F1 chung để thấy tác động lên các lớp còn lại.

```python
print(Counter(source["train"]["sentiment"]))
print(Counter(parts["train"]["sentiment"]))

char_model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2),
    LogisticRegression(max_iter=1000, random_state=seed),
)
char_model.fit(train["sentence"], train["sentiment"])
guess = char_model.predict(validation["sentence"])
print("Số cột ký tự:", len(char_model[0].vocabulary_))
print("Macro-F1 ký tự:", f1_score(y_val, guess, labels=labels,
                                 average="macro", zero_division=0))
print("Macro-F1 âm tiết:", validation_scores["logistic"])
```
