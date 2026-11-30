# Bài CV7.7 – Theo dõi lỗi sau triển khai

> **CV7 · 2 buổi** · Buổi 1 thiết kế nhật ký và cảnh báo dịch chuyển. Buổi 2 phân nhóm lỗi và lập quy trình cập nhật.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Ghi log đủ để nối lúc dự đoán với phiên bản, nhóm nguồn và nhãn đến sau.
- Phát hiện dịch chuyển đầu vào bằng histogram cố định.
- Đo chất lượng theo nhóm có nhãn và lập tiêu chí canary, rollback.

## Ôn nhanh kiến thức cần có

CV2.9 hiệu chuẩn điểm, CV3.10 phân tích theo nhóm, CV6.7 thử chuyển miền, CV7.6 đo thời gian.

## Mở đầu

Sau khi đổi đèn ở một trạm, số ảnh bị mô hình trả điểm thấp tăng. Dữ liệu nhãn chỉ đến cuối ngày. Nhóm vận hành phải phân biệt tín hiệu để điều tra với bằng chứng mô hình thực sự sai nhiều hơn.

## Trực giác

Hãy nghĩ đến bảng theo dõi một máy sản xuất. Đồng hồ rung có thể báo cần kiểm tra. Để biết sản phẩm hỏng hay không, vẫn phải đo sản phẩm thật. Giữ mốc phiên bản cũng giống ghi đã dùng loại công cụ nào ở mỗi ca.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Data drift | Dịch chuyển phân bố dữ liệu | Thống kê đầu vào thay đổi qua cửa sổ thời gian. | Độ sáng ở trạm B giảm. |
| Delayed labels | Nhãn đến sau | Nhãn xác nhận có sau suy luận. | Kiểm hàng cuối ca. |
| Error slice | Nhóm phân tích lỗi | Nhóm mẫu định trước để theo dõi riêng. | Theo trạm, độ sáng hoặc cỡ vật. |
| Canary | Phát hành thử ở phạm vi nhỏ | Chạy model mới trên phần lưu lượng đã định. | Một trạm trong ca đầu. |
| Rollback | Quay về phiên bản trước | Khôi phục bundle đã kiểm chứng. | Chuyển cả graph và preprocessing về v1. |

### Cảnh báo và xác minh

Nhật ký tối thiểu có mốc UTC, ID sự kiện, nhóm nguồn, phiên bản model và tiền xử lý, điểm dự đoán, trạng thái lỗi, latency và đặc trưng tổng hợp. Lưu mã nhãn hoặc chuẩn thật ở bảng riêng rồi nối theo ID. Chỉ lưu ảnh khi có mục đích và thẩm quyền phù hợp. Gộp theo lô và phiên bản. Với nhãn đến sau, báo độ phủ nhãn và cách lấy mẫu trước khi đọc accuracy.

Với tỷ phần histogram tham chiếu $p_j$ và hiện tại $q_j$ trên cùng bin j, $TV=\tfrac12\sum_j|p_j-q_j|$. Các tỷ phần không có đơn vị, TV nằm trong [0,1]. Ví dụ (0,75;0,25) thành (0,50;0,50) thì TV = 0,25. Cỡ mẫu và thay đổi chu kỳ vận hành có thể ảnh hưởng. Chọn bin, cửa sổ, mẫu số tối thiểu và ngưỡng trước khi chạy. Nếu score thấp tăng nhưng nhãn chưa đủ, mở điều tra và lấy mẫu chấm. Nếu có bằng chứng chất lượng giảm, ưu tiên nhóm ảnh cần sửa.

### Quy trình cập nhật

Tái hiện ca lỗi với đúng phiên bản và input khi có quyền. Kiểm tra thay đổi thiết bị hoặc upstream trước. Tạo tập sửa riêng, giữ test độc lập và báo theo nhóm. Chạy parity, benchmark và shadow nếu phù hợp. Canary chỉ bắt đầu khi đã chốt mục tiêu quality, p95 và tỷ lệ lỗi. Lưu bundle cũ cùng manifest và thực hiện rollback nếu vượt ngưỡng. Ví dụ theo dõi ít nhất 200 mẫu có nhãn mỗi nhóm theo SLA đã định, tránh lấy quy mô minh họa làm tiêu chuẩn chung.

## Thực hành Colab

### Ô 1 – Kiểm thước đo drift

Python chuẩn. Hai histogram mô phỏng đã chuẩn hóa.

```python
def tv(a, b):
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b, strict=True))


print(tv([0.75, 0.25], [0.5, 0.5]))
```

```text
0.25
```

### Ô 2 – Tạo cửa sổ tham chiếu và hiện tại

Dùng NumPy và scikit-learn. Digits thật, seed 77 và 78. Hai cửa sổ tách theo ID ảnh gốc. Chỉ nửa mẫu hiện tại được mô phỏng đổi trạm bằng dịch một pixel và tối đi. [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
from datetime import datetime, timedelta, timezone
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

digits = load_digits()
x, y = digits.images / 16, digits.target
fit, held = train_test_split(range(len(y)), test_size=0.4,
                             stratify=y, random_state=77)
reference, current = train_test_split(held, test_size=0.5,
                                      stratify=y[held], random_state=78)
model = LogisticRegression(max_iter=500).fit(x[fit].reshape(-1, 64), y[fit])


def changed(images):
    shifted = np.zeros_like(images)
    shifted[:, :, 1:] = images[:, :, :-1] * 0.65
    return shifted


origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
events, review = [], {}
rng = np.random.default_rng(79)
for window, ids in (("reference", reference), ("current", current)):
    for step, index in enumerate(ids):
        group = "B" if step % 2 else "A"
        images = x[[index]]
        if window == "current" and group == "B":
            images = changed(images)
        start = perf_counter_ns()
        probs = model.predict_proba(images.reshape(1, 64))[0]
        latency_ms = (perf_counter_ns() - start) / 1e6
        event = f"{window}-{step}"
        timestamp = origin + timedelta(days=(window == "current"),
                                       seconds=step)
        events.append(dict(event=event, time=timestamp.isoformat(),
                           window=window, group=group, model="v1",
                           preprocessing="digits_div16_v1",
                           status="ok", latency_ms=latency_ms,
                           mean_luma=float(images.mean()),
                           predicted=int(probs.argmax()),
                           confidence=float(probs.max())))
        if rng.random() < 0.3:
            review[event] = int(y[index])

print(len(events), len(review))
```

```text
719 218
```

### Ô 3 – Đo drift và chất lượng theo nhóm

Chạy sau ô 1–2. Bin và ngưỡng minh họa được chốt trước. Mỗi dòng là số sự kiện, số có nhãn, tỷ phần confidence < 0,70 và accuracy trên phần có nhãn. Chỉ mở cảnh báo TV nếu cả hai cửa sổ có ít nhất 100 sự kiện.

```python
bins = [0., 0.15, 0.25, 0.35, 0.45, 1.01]


def stats(window, group):
    subset = [e for e in events if e["window"] == window
              and e["group"] == group]
    finished = [e for e in subset if e["event"] in review]
    counts, _ = np.histogram([e["mean_luma"] for e in subset], bins=bins)
    low = sum(e["confidence"] < 0.70 for e in subset) / len(subset)
    accuracy = (sum(e["predicted"] == review[e["event"]] for e in finished)
                / len(finished)) if finished else None
    print(window, group, len(subset), len(finished), round(low, 3),
          None if accuracy is None else round(accuracy, 3))
    return counts / len(subset), len(subset)


for group in ("A", "B"):
    before, n_before = stats("reference", group)
    after, n_after = stats("current", group)
    drift = tv(before, after)
    alert = min(n_before, n_after) >= 100 and drift >= 0.20
    print("TV", group, round(float(drift), 3), bool(alert))
```

```text
reference A 180 50 0.117 1.0
current A 180 60 0.078 0.983
TV A 0.006 False
reference B 179 54 0.089 0.981
current B 180 54 0.789 0.426
TV B 0.983 True
```

Trong mô phỏng, trạm B có cảnh báo TV và accuracy trên 54 nhãn kiểm tra giảm từ 0,981 xuống 0,426. Báo kèm 54/180 mẫu hiện tại có nhãn. Ở trạm A, monitor không mở cảnh báo TV với cùng cấu hình.

## Lỗi thường gặp

- Coi confidence thấp là sai đã xác nhận. Chốt nhãn đến sau và đọc độ phủ.
- So histogram dùng bin thay đổi giữa cửa sổ. Giữ biên bin, phạm vi và cỡ mẫu tối thiểu cố định.
- Cập nhật graph nhưng quên version tiền xử lý. Đóng gói và rollback cùng bundle.

## Ứng dụng thực tế

- Tìm ca đổi đèn ở dây chuyền kiểm định.
- Phát hiện thay đổi chất lượng scan trước khi cập nhật bộ OCR.

## Tóm tắt

- Nhật ký giúp nối điểm, phiên bản và nhãn kiểm chứng.
- Drift là tín hiệu điều tra, chất lượng đánh giá trên nhãn.
- Giữ test độc lập, canary theo tiêu chí đã chốt và chuẩn bị rollback.

```text
Suy luận → log phiên bản và thống kê → drift → lấy nhãn → phân nhóm lỗi → cập nhật
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Nhãn đến sau là gì?

- A. Chuẩn thật xuất hiện sau suy luận
- B. Seed mới
- C. ID nhóm
- D. Tham số histogram

**Câu 2.** Log nào nối được với nhãn?

- A. Chỉ độ sáng
- B. ID sự kiện ổn định
- C. Chỉ tên ngưỡng
- D. Chỉ RAM

**Câu 3.** Canary nghĩa gì?

- A. Bật cho mọi người ngay
- B. Kiểm SHA của tệp
- C. Phát hành ở phạm vi nhỏ
- D. Bỏ model cũ

**Câu 4.** Rollback cần khôi phục gì?

- A. Chỉ timestamp
- B. Chỉ label test
- C. Chỉ FPS
- D. Bundle tương thích trước đó

### Vận dụng

**Câu 5.** TV của (0,75;0,25) và (0,50;0,50)?

- A. 0,25
- B. 0,5
- C. 1
- D. 0

**Câu 6.** 100 sự kiện, 30 có nhãn. Độ phủ nhãn?

- A. 100%
- B. 30%
- C. 70%
- D. 3%

**Câu 7.** Nếu mọi ảnh confidence thấp nhưng có nhãn đúng, điều nào có thể xảy ra?

- A. Accuracy luôn 0
- B. IoU luôn 1
- C. Accuracy vẫn cao
- D. Drift luôn 1

**Câu 8.** Muốn so TV giữa cửa sổ phải giữ gì?

- A. Chỉ ngày
- B. Chỉ người chạy
- C. Hai file khác
- D. Cùng bin

### Phân tích

**Câu 9.** Trạm B đổi độ sáng, TV vượt ngưỡng nhưng chưa có nhãn. Làm gì?

- A. Mở điều tra và lấy mẫu kiểm
- B. Kết luận lỗi chắc chắn
- C. Retrain bằng nhãn giả ngay
- D. Xóa log

**Câu 10.** Nhãn chỉ lấy ở ảnh model báo mạnh. Accuracy trên mẫu kể gì?

- A. Đại diện chắc toàn nguồn
- B. Phản ánh tập được chọn, cần báo thiên lệch
- C. Không cần số lượng
- D. Luôn bằng độ phủ

## Bài tập thực hành

### Bài 1 – Cơ bản

Tính TV của (1,0) và (0,1), đọc ý nghĩa.

```python
a, b = (1, 0), (0, 1)
# TODO: gọi tv và giải thích
```

### Bài 2 – Trung bình

Dùng Digits thật của bài. Thử nhãn chỉ xuất hiện ở nhóm confidence thấp. So độ phủ và accuracy trên mẫu với lấy mẫu ngẫu nhiên. [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
candidate = [e for e in events if e['confidence'] < 0.7]
# TODO: dùng nhãn chuẩn để mô phỏng quy tắc chấm có chọn lọc
```

### Bài 3 – Thử thách

Thiết kế kế hoạch canary cho mô hình cập nhật. Tiêu chí gồm ngưỡng trước khi chạy, số mẫu, phiên bản khôi phục và diễn tập khi nhãn chưa tới.

```python
release = {}
# TODO: xác định mục tiêu và mốc dừng
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Drift có chắc đồng nghĩa accuracy giảm? | Cần dữ liệu có nhãn. |
| Nhãn đến sau nối bằng gì? | ID sự kiện. |
| TV cần điều gì về histogram? | Cùng bin và tỷ phần. |
| Canary áp dụng ở phạm vi nào? | Một phần đã định. |
| Rollback gồm gì? | Model và cấu hình tương thích trước đó. |

## Đọc thêm và câu hỏi chuyển bài

Đồ án cuối cần bằng chứng gì để người khác tái lập từ dữ liệu, test đến demo? [Đồ án tổng hợp Computer Vision](bai_cv7.08_do_an_tong_hop_computer_vision.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Nhãn kiểm chứng không luôn có ngay. B, C, D khác vai trò.
2. **B**. ID làm khóa nối. A, C, D không định danh sự kiện.
3. **C**. Giới hạn phạm vi thử. A và D tăng rủi ro, B là kiểm tệp.
4. **D**. Gồm graph và cấu hình liên quan. A, B, C bỏ mô hình.
5. **A**. Tổng lệch 0,5 rồi chia 2. B thiếu chia, C và D sai.
6. **B**. 30/100. A giả định đủ, C là phần thiếu, D sai tỷ lệ.
7. **C**. Confidence và độ đúng khác đại lượng. A, B, D không suy ra.
8. **D**. Bin xác định các thành phần so. A, B, C không đủ.
9. **A**. Drift cung cấp tín hiệu. B và C suy diễn chất lượng, D mất bằng chứng.
10. **B**. Chọn theo model thay đổi phân bố mẫu. A, C, D không xử lý thiên lệch.

### Lời giải thực hành

#### Bài 1 – Cơ bản

TV bằng 1 vì không chung khối xác suất theo bin.

```python
assert tv(a, b) == 1
```

#### Bài 2 – Trung bình

Nối theo ID sự kiện để lấy nhãn. Giữ số nhãn gần bằng hai cấu hình nếu so độ thiên lệch. Báo kết quả trên mẫu và kết quả toàn tập ở mô phỏng để thấy độ lệch.

#### Bài 3 – Thử thách

Ghi điều kiện dừng tức thời theo lỗi runtime/p95, và điều kiện về accuracy sau khi đủ nhãn. Giữ manifest phiên bản cũ và ghi kết quả diễn tập.
