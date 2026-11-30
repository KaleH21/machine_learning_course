# Bài CV7.8 – Đồ án tổng hợp Computer Vision

> **CV7 · 4 buổi** · Buổi 1 chốt yêu cầu và dữ liệu. Buổi 2 chạy baseline và chọn mô hình. Buổi 3 chấm test. Buổi 4 kiểm tra ONNX, demo và bàn giao.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Ghi nguồn dữ liệu, manifest split và tiêu chí nghiệm thu.
- So baseline và mô hình trên tập test độc lập theo cùng thước đo.
- Xuất ONNX, kiểm tra xác suất và chạy demo dự đoán.
- Phân tích ca sai và ghi giới hạn vận hành.

## Ôn nhanh kiến thức cần có

Ôn chia tập ở 1.11, phân loại ở CV2, parity ở CV7.5, benchmark ở CV7.6 và theo dõi ở CV7.7.

## Mở đầu

Một thư viện ảnh sản phẩm muốn gợi ý nhóm như giày, túi hoặc áo. Nhóm triển khai cần biết mô hình hơn baseline bao nhiêu, lớp nào còn nhầm và liệu runtime đóng gói có trả kết quả tương đương.

## Trực giác

Một hồ sơ nghiệm thu cần cả hàng mẫu, phép đo và bản hướng dẫn chạy. Một con số đẹp về độ đúng chỉ là một phần. Người khác phải tìm lại đúng phiên bản, đúng mẫu, và hiểu phần nào của quy trình còn cần con người kiểm tra.

## Phần 1 – Đề bài và yêu cầu nộp

Bản thực hành dùng Fashion-MNIST chứa ảnh sản phẩm xám 28 × 28 thuộc 10 lớp. Giữ tập test chính thức tách khỏi 60.000 ảnh train chính thức. Từ train lấy theo seed 87 mỗi lớp 500 ảnh fit và 100 ảnh validation. Không dùng test để chọn C, baseline, hay định dạng đầu vào. Dùng baseline centroid theo lớp và logistic đa lớp. Dữ liệu đồ án này tách khỏi dữ liệu Digits, BloodMNIST và ảnh mẫu đã dùng ở các bài trước. [Nguồn Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)

Nộp nguồn dữ liệu và manifest split, notebook từ tải đến test, một bảng accuracy và macro F1, thống kê theo lớp và ít nhất ba ca lỗi có ID, tệp ONNX, kết quả parity, demo một ảnh và giới hạn. Bản mẫu dùng ảnh sản phẩm đã định dạng sẵn. Ảnh người dùng tự chụp có nền, góc và kích thước khác cần bộ dữ liệu riêng.

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Baseline | Đường cơ sở | Mô hình đơn giản để đối chiếu. | Chọn tâm lớp gần nhất. |
| Validation | Tập chọn cấu hình | Dùng chọn tham số trước test. | Chọn C logistic bằng macro F1. |
| Macro F1 | F1 trung bình đều theo lớp | Mỗi lớp chiếm trọng số bằng nhau. | Lớp 0,6 và 0,8 cho trung bình 0,7. |
| Independent test | Tập kiểm tra độc lập | Giữ riêng khỏi fit và chọn cấu hình. | 10.000 ảnh test chính thức. |
| Deployment contract | Hợp đồng triển khai | Điều kiện đầu vào và kiểu đầu ra đã chốt. | uint8 xám 28 × 28, nhãn 0–9. |

## Phần 2 – Kiểm tra và vận hành

F1 của một lớp là $2TP/(2TP+FP+FN)$. TP, FP và FN là số ảnh tương ứng đúng lớp, nhầm vào lớp và bỏ sót lớp. Nếu TP=3, FP=1, FN=2 thì F1 là 6/9 ≈ 0,667. Macro F1 lấy trung bình đều các lớp. Accuracy là số ảnh đúng chia tổng ảnh. So hai mô hình theo cùng test. Tiêu chí mô phỏng là macro F1 logistic cao hơn baseline ít nhất 0,05 và sai lệch xác suất trước/sau ONNX dưới 0,0001 trong bộ đối chiếu. Dùng test để báo kết quả cuối, kể cả không đạt.

Demo chạy trên CPU nhận ảnh xám uint8 đúng lưới, chuẩn hóa một lần, đưa vào ONNX và trả tên lớp và điểm. Độ trễ demo tính theo p50/p95 của thao tác batch 1 có warmup. Đo trên thiết bị đang chạy, không dùng số này làm cam kết ngoài workload. Theo dõi tỷ lệ ảnh sai định dạng và số ca mô hình nhầm khi có nhãn kiểm. Chưa có nhãn thật từ ảnh bên ngoài thì giữ kết quả là gợi ý. [ONNX Runtime](https://onnxruntime.ai/docs/api/python/api_summary.html)

Bạn có thể chọn đề tài phân đoạn, theo dõi hoặc đo hình dạng thay cho phân loại. Khi đó thay thước đo bằng mask IoU, lỗi theo clip hoặc MAE theo mm. Giữ cấu trúc bàn giao và thử trên dữ liệu giữ độc lập với mẫu dùng học.

## Phần 3 – Thực hành Colab

### Bước 1 – Tải bốn tệp IDX và kiểm tra kích thước

Dùng NumPy có sẵn trên Colab. Dữ liệu tải từ thư mục gốc của dự án Fashion-MNIST. Gzip chứa header big-endian, mã 2051 cho ảnh và 2049 cho nhãn.

```python
from gzip import open as gzip_open
from pathlib import Path
from struct import unpack
from urllib.request import urlretrieve

import numpy as np

root = Path("fashion_data")
root.mkdir(exist_ok=True)
repo = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
base = repo + "master/data/fashion/"


def data_file(name):
    output = root / name
    if not output.is_file():
        partial = output.with_suffix(".part")
        urlretrieve(base + name, partial)
        partial.replace(output)
    return output


def read_split(prefix):
    with gzip_open(data_file(prefix + "-images-idx3-ubyte.gz"), "rb") as f:
        magic, n, h, w = unpack(">4I", f.read(16))
        image = np.frombuffer(f.read(), dtype=np.uint8)
    with gzip_open(data_file(prefix + "-labels-idx1-ubyte.gz"), "rb") as f:
        y_magic, y_count = unpack(">2I", f.read(8))
        label = np.frombuffer(f.read(), dtype=np.uint8)
    if (magic, y_magic, h, w, y_count) != (2051, 2049, 28, 28, n):
        raise ValueError("Header IDX không đúng")
    if image.size != n * h * w or label.size != n or (label > 9).any():
        raise ValueError("Dữ liệu IDX thiếu hoặc nhãn không hợp lệ")
    return image.reshape(n, h, w), label


train_images, train_labels = read_split("train")
test_images, test_labels = read_split("t10k")
print(train_images.shape, test_images.shape)
```

```text
(60000, 28, 28) (10000, 28, 28)
```

### Bước 2 – Ghi split, fit centroid và chọn logistic

Sau bước 1. Dùng scikit-learn. C lấy từ lưới đã chốt. Từ mỗi lớp lấy đúng 600 ID gốc train, dùng 500 fit và 100 validation. Khóa số luồng số học trong bước fit.

```python
import csv

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

rng = np.random.default_rng(87)
fit_ids, dev_ids = [], []
for label in range(10):
    ids = rng.permutation(np.flatnonzero(train_labels == label))[:600]
    fit_ids.extend(ids[:500])
    dev_ids.extend(ids[500:])
assert not (set(fit_ids) & set(dev_ids))


def preprocess(images):
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("Cần batch ảnh xám 28 × 28")
    if images.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào cần dtype uint8")
    return images.reshape(-1, 784).astype(np.float32) / 255


x_fit, y_fit = preprocess(train_images[fit_ids]), train_labels[fit_ids]
x_dev, y_dev = preprocess(train_images[dev_ids]), train_labels[dev_ids]
centers = np.stack([x_fit[y_fit == label].mean(0) for label in range(10)])


def baseline(x):
    # Bỏ số hạng bình phương của query, chung cho tất cả lớp.
    return (2 * x @ centers.T - (centers ** 2).sum(1)).argmax(1)


candidates = []
with threadpool_limits(limits=2):
    for c in (0.1, 1.0):
        candidate = LogisticRegression(C=c, max_iter=600).fit(x_fit, y_fit)
        f1 = f1_score(y_dev, candidate.predict(x_dev), average="macro")
        candidates.append((f1, c, candidate))
        print("validation", c, round(f1, 3))
_, chosen_c, model = max(candidates, key=lambda item: (item[0], -item[1]))
print("C đã chọn", chosen_c)

with open("cv7_split.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["official_split", "role", "image_id"])
    for role, ids in (("fit", fit_ids), ("validation", dev_ids)):
        writer.writerows(("train", role, int(uid)) for uid in ids)
    writer.writerows(("t10k", "test", uid) for uid in range(len(test_labels)))
```

```text
validation 0.1 0.824
validation 1.0 0.806
C đã chọn 0.1
```

### Bước 3 – Chấm test độc lập và xuất ca sai

Sau bước 2. Báo accuracy, macro F1, recall theo lớp và ba cặp nhãn nhầm phổ biến nhất của logistic. Tệp CSV ghi đầy đủ 10.000 dòng.

```python
from sklearn.metrics import accuracy_score, confusion_matrix

labels = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
x_test = preprocess(test_images)
with threadpool_limits(limits=2):
    baseline_pred = baseline(x_test)
    model_pred = model.predict(x_test)

scores = {}
for name, pred in (("centroid", baseline_pred), ("logistic", model_pred)):
    acc = accuracy_score(test_labels, pred)
    f1 = f1_score(test_labels, pred, average="macro")
    scores[name] = f1
    print(name, round(acc, 3), round(f1, 3))
print("đạt mục tiêu F1", scores["logistic"] - scores["centroid"] >= 0.05)

matrix = confusion_matrix(test_labels, model_pred, labels=range(10))
pairs = []
for i, name in enumerate(labels):
    print(name, int(matrix[i].sum()), round(matrix[i, i]/matrix[i].sum(), 3))
    pairs.extend((int(matrix[i, j]), i, j) for j in range(10) if j != i)
for n, i, j in sorted(pairs, reverse=True)[:3]:
    sample = int(np.flatnonzero((test_labels == i) & (model_pred == j))[0])
    print(labels[i], "→", labels[j], n, "ví dụ ID", sample)

with open("cv7_test.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["image_id", "truth", "centroid", "logistic"])
    writer.writerows((i, int(y), int(a), int(b)) for i, (y, a, b)
                     in enumerate(zip(test_labels, baseline_pred, model_pred)))
```

### Bước 4 – Cài trình chuyển đổi và runtime

Chạy riêng. Bài dùng ONNX FP32 và CPU.

```python
%pip install -q onnx==1.20.1 onnxruntime==1.23.2 skl2onnx==1.19.1
```

### Bước 5 – Xuất và kiểm tra bundle

Sau bước 2 và 4. Xuất xác suất dạng tensor. Chọn 32 ảnh validation làm bộ parity, tách khỏi việc báo accuracy test.

```python
import onnx
import onnxruntime as ort
from skl2onnx import to_onnx

bundle = to_onnx(model, x_fit[:1], target_opset=17,
                 options={id(model): {"zipmap": False}})
onnx.checker.check_model(bundle)
onnx.save_model(bundle, "fashion_cv7.onnx")
options = ort.SessionOptions()
options.intra_op_num_threads = 1
runtime = ort.InferenceSession(
    "fashion_cv7.onnx", options, providers=["CPUExecutionProvider"]
)
input_name = runtime.get_inputs()[0].name
parity = x_dev[np.r_[0:10, 100:110, 200:212]]
predicted, probability = runtime.run(None, {input_name: parity})
expected = model.predict_proba(parity)
np.testing.assert_allclose(probability, expected, atol=1e-4, rtol=0)
np.testing.assert_array_equal(predicted, model.predict(parity))
print(len(parity), f"{np.abs(probability - expected).max():.8f}")
```

```text
32 0.00000095
```

### Bước 6 – Demo một ảnh và đo p50/p95

Sau bước 3 và 5. Lấy ảnh test ID 0. Đo cùng ảnh 50 lượt sau warmup 10, gồm chuẩn hóa và suy luận. Kết quả p50/p95 phụ thuộc thiết bị.

```python
from math import ceil
from time import perf_counter


def demo(image):
    batch = preprocess(image[None])
    predicted, probability = runtime.run(None, {input_name: batch})
    index = int(predicted[0])
    return labels[index], float(probability[0, index])


image = test_images[0]
for _ in range(10):
    demo(image)

latencies = []
for _ in range(50):
    start = perf_counter()
    result = demo(image)
    latencies.append(1000 * (perf_counter() - start))

ordered = sorted(latencies)
print("chuẩn", labels[test_labels[0]], "demo", (result[0], round(result[1], 3)))
print("p50/p95 ms", [round(ordered[ceil(p*len(ordered))-1], 3)
                     for p in (0.5, 0.95)])
```

```text
chuẩn Ankle boot demo ('Ankle boot', 0.518)
p50/p95 ms [0.014, 0.015]
```

## Phần 4 – Đọc kết quả nghiệm thu

Kết quả mẫu dùng scikit-learn 1.6.1 và ONNX Runtime 1.23.2 trên CPU Windows. Tập test có 10.000 ảnh. Macro F1 tăng 0,149 so với baseline và sai lệch xác suất trên 32 mẫu parity nằm trong dung sai đã chốt.

| Phương pháp | Accuracy | Macro F1 |
|---|---|---|
| Centroid | 0,678 | 0,674 |
| Logistic | 0,824 | 0,823 |

Trong mô hình logistic, lớp Shirt chỉ nhận đúng 519/1.000 ảnh. Ba cặp sai nhiều nhất cho biết nên lấy mẫu nào để rà soát. Dùng ID theo thứ tự trong tệp test chính thức để mở đúng ảnh.

| Chuẩn → dự đoán | Số ca | ID ảnh minh họa |
|---|---|---|
| Shirt → T-shirt/top | 153 | 40 |
| Pullover → Coat | 145 | 219 |
| Shirt → Pullover | 143 | 117 |

Ba cặp đều thuộc các lớp trang phục thân trên. Khi xem ảnh, ghi đặc điểm còn nhìn được ở lưới 28 × 28 như dáng tay và cổ áo. Điểm trên benchmark dùng ảnh đã cắt và chuẩn hóa. Để đưa demo vào kho ảnh thật, chấm thêm ảnh đúng nguồn sử dụng và đo lại độ trễ trên thiết bị đích.

## Lỗi thường gặp

- Dùng test chính thức để chọn C và vẫn gọi là kiểm độc lập. Chỉ chọn cấu hình trên validation.
- Đưa ảnh lạ kích thước hoặc loại dữ liệu vào hàm demo. Kiểm shape và dtype ở ranh giới.
- Báo accuracy chung và bỏ cặp lớp khó. In recall từng lớp và ảnh mẫu theo ID.

## Ứng dụng thực tế

- Gợi ý nhãn ảnh sản phẩm theo tập lớp đã định.
- Áp dụng cùng hồ sơ nghiệm thu cho bộ phân đoạn hoặc bộ đo kích thước trên dây chuyền.

## Tóm tắt

- Ghi nguồn và split để tái lập.
- So baseline với mô hình trên test độc lập và đọc lỗi theo nhóm.
- Chạy parity và demo rồi ghi giới hạn dữ liệu đích.

```text
Nguồn → fit và validation → chốt → test → bảng lỗi → ONNX → demo và vận hành
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Baseline đóng vai trò gì?

- A. Đối chứng đơn giản
- B. Tập nhãn mới
- C. Bộ format
- D. Đồng hồ

**Câu 2.** Tập nào chọn C?

- A. Official test
- B. Validation
- C. Dùng mọi dữ liệu
- D. Chỉ ảnh demo

**Câu 3.** Macro F1 gộp thế nào?

- A. Tổng mọi pixel
- B. Chọn lớp đông
- C. Trung bình đều F1 của lớp
- D. Chỉ lớp tốt nhất

**Câu 4.** Hợp đồng demo nhận gì?

- A. Ảnh RGB mọi cỡ
- B. Đầu vào văn bản
- C. Tensor float đã chia hai lần
- D. Ảnh xám uint8 28×28

### Vận dụng

**Câu 5.** TP=3, FP=1, FN=2. F1?

- A. 6/9
- B. 3/6
- C. 6/7
- D. 9/6

**Câu 6.** Mỗi lớp 500 fit và 100 validation, 10 lớp. Tập fit có?

- A. 6000
- B. 5000
- C. 1000
- D. 600

**Câu 7.** Accuracy 80%, 10.000 test nghĩa có khoảng bao nhiêu ảnh đúng?

- A. 800
- B. 2000
- C. 8000
- D. 80

**Câu 8.** ONNX sai khác 0,00002 với ngưỡng 0,0001. Kết quả parity tuyệt đối?

- A. Không đạt
- B. Thiếu test chắc chắn
- C. Cần đổi seed
- D. Đạt ở bộ mẫu

### Phân tích

**Câu 9.** Điểm test cao nhưng ảnh điện thoại có nền mới. Cần làm gì?

- A. Đo bằng ảnh điện thoại giữ riêng
- B. Tin điểm cũ luôn chuyển được
- C. Gán cùng nhãn cho mọi ảnh
- D. Kiểm chỉ định dạng tệp

**Câu 10.** Sai lớp Shirt nhiều nhưng điểm chung cao. Báo thế nào?

- A. Chỉ giữ accuracy chung
- B. Xem recall lớp và các lớp nhầm nhiều
- C. Hủy lớp sau khi xem test
- D. Bỏ toàn bộ lỗi

## Bài tập thực hành

### Bài 1 – Cơ bản

Tự tính F1 cho TP=4, FP=2, FN=2 rồi so công thức.

```python
tp, fp, fn = 4, 2, 2
# TODO: tính F1 theo số đếm
```

### Bài 2 – Trung bình

Dùng Fashion-MNIST thật của dự án. Xem ba ID lớp Shirt bị nhầm và so ảnh với centroid của hai lớp. [Nguồn Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)

```python
shirt = 6
bad = np.flatnonzero((test_labels == shirt) & (model_pred != shirt))
# TODO: mở ba ảnh, vẽ cạnh centroid và đọc cặp lớp
```

### Bài 3 – Thử thách

Xây một đồ án CV trên dữ liệu ngoài ví dụ, có thể chọn phân đoạn hoặc đo. Tiêu chí gồm nguồn có quyền sử dụng, split theo nhóm, test độc lập, baseline, demo và giới hạn đã đo.

```python
deliverables = []
# TODO: chốt giao thức và kiểm đầy đủ các mục bàn giao
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Báo split để làm gì? | Người khác tái lập và kiểm rò rỉ. |
| Macro F1 cân theo gì? | Mỗi lớp trọng số bằng nhau. |
| Khi nào đọc test? | Sau khi khóa cấu hình. |
| Parity kiểm gì? | Điểm và nhãn trước/sau xuất. |
| Demo cần ghi giới hạn gì? | Kiểu ảnh, miền và thiết bị đã thử. |

## Đọc thêm và câu hỏi chuyển bài

Sau đồ án, bạn cần thêm bước nào để chuyển bản demo thành dịch vụ có giám sát? [Lộ trình triển khai sản phẩm](../../lo_trinh.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Baseline cho mốc so. B, C, D không phải mô hình đối chứng.
2. **B**. Validation dùng chọn tham số. A mất độc lập, C và D không đúng giao thức.
3. **C**. Macro cân trọng số lớp. A, B, D thiếu mục tiêu này.
4. **D**. Kiểu đã chốt. A, B, C vi phạm shape hoặc dtype.
5. **A**. 2TP=6, mẫu 9. B, C, D sai công thức.
6. **B**. 10×500=5000. A gộp cả validation, C là validation, D một lớp cả hai.
7. **C**. 0,8×10.000=8.000. A thiếu bậc, B là phần sai, D nhầm phần trăm.
8. **D**. Sai khác nằm trong dung sai. A sai so sánh, B và C không quyết định parity.
9. **A**. Cần dữ liệu miền sử dụng. B, C, D không kiểm được thay đổi nguồn.
10. **B**. Phân tích theo lớp chỉ ra vấn đề. A, C, D che hoặc làm lệch đánh giá.

### Lời giải thực hành

#### Bài 1 – Cơ bản

F1 bằng 8/12 = 2/3.

```python
assert 2*tp / (2*tp + fp + fn) == 2/3
```

#### Bài 2 – Trung bình

Vẽ từng ảnh gốc với nhãn chuẩn và dự đoán. Kiểm xem loại áo có hình dáng tương tự và điểm model có cao không. Không dùng các ảnh này để chỉnh C rồi báo lại test cũ.

#### Bài 3 – Thử thách

Dùng ít nhất một baseline có thể giải thích. Chốt metric và ngưỡng trước test. Mỗi lỗi đi kèm ID và điều kiện. Nếu không đạt, ghi rõ bước tiếp theo và giữ nguyên bảng test.
