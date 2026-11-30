# Bài CV7.3 – Phát hiện bất thường trong ảnh

> **CV7 · 2 buổi** · Buổi 1 học từ ảnh bình thường và tạo bản đồ sai lệch. Buổi 2 so mô hình có nhãn, chấm theo ảnh và pixel.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Phân biệt phân loại lỗi có nhãn với học từ ảnh bình thường.
- Chọn ngưỡng bằng validation và đo tỷ lệ báo nhầm trên ảnh tốt.
- Chấm bản đồ bất thường bằng nhãn vùng khi có.

## Ôn nhanh kiến thức cần có

Ôn phân loại ở CV2, Dice và IoU ở CV4.2, chia theo nguồn ở CV3.10.

## Mở đầu

Nhà máy có hàng nghìn ảnh linh kiện đạt chuẩn nhưng rất ít ảnh nứt. Người vận hành cần biết ảnh nào phải xem lại và điểm nào trên ảnh có dấu hiệu khác thường.

## Trực giác

Một cách là cho người kiểm tra xem nhiều vết lỗi đã biết. Cách khác là cho họ quan sát kỹ vật tốt, sau đó tìm phần khác mẫu quen thuộc. Cách thứ hai có thể báo lỗi mới, cũng dễ báo nhầm khi máy đổi đèn hoặc vật bị đặt lệch.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Supervised defect classification | Phân loại lỗi có nhãn | Học từ ảnh tốt và ảnh đã gán lỗi. | Thấy ảnh có vết nứt trong train. |
| One-class anomaly detection | Phát hiện bất thường từ một lớp | Fit mẫu bình thường rồi đo độ khác biệt. | Đo sai lệch so với ảnh chữ số 0 thường. |
| Anomaly map | Bản đồ bất thường | Mỗi pixel hoặc patch có điểm khác thường. | Góc ảnh có điểm cao vì xuất hiện đốm. |
| False positive rate | Tỷ lệ dương giả | Tỷ phần mẫu thật bình thường bị báo lỗi. | 5/100 ảnh tốt bị báo nhầm. |

### Hai mức đầu ra

Bộ phân loại có nhãn trả điểm ảnh. Bộ học ảnh bình thường có thể trả bản đồ trước rồi giảm thành điểm ảnh, chẳng hạn lấy giá trị lớn nhất. Mô hình minh họa giả định ảnh đã căn tương đối. Tại pixel i, điểm $s_i=|x_i-\mu_i|/(\sigma_i+\epsilon)$, với x là ảnh đã chia về [0,1], μ và σ là trung bình và độ lệch chuẩn trên ảnh train bình thường, ε là hằng ổn định. Các đại lượng cùng thang cường độ, s không đơn vị. Ví dụ x=0,8, μ=0,2, σ=0,05, ε=0,15, điểm là 0,6/0,20=3. Dùng max nhạy với đốm nhỏ. Có thể thử phân vị cao hoặc gộp patch khi nhiều điểm nhiễu.

FPR ảnh dùng số ảnh tốt bị báo chia số ảnh tốt. Recall lỗi lấy số ảnh lỗi được phát hiện chia số ảnh lỗi. FPR pixel trên ảnh tốt có mẫu số là số pixel trên ảnh tốt, trả lời câu khác. Với mask dự đoán có 4 pixel, mask chuẩn có 4, giao 3, IoU bằng 3/5=0,6. Khi đánh giá vị trí, đọc IoU cùng số ảnh lỗi và chấm cả ảnh bị bỏ sót. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)

### Giao thức bài này

Dùng ảnh chữ số 0 từ Digits làm nền bình thường. Chia ảnh gốc rồi tạo bản lỗi bằng cách đảo màu một ô 2 × 2 ở góc. Bộ một lớp chỉ học ảnh tốt. Logistic dùng ảnh tốt và ảnh lỗi mô phỏng cùng tập train. Hai bộ dùng phân vị 95 trên điểm ảnh tốt ở validation làm ngưỡng. Các ảnh ở test không dùng chốt ngưỡng. Kết quả kiểm tra bộ chấm và kiểu lỗi đã định, chưa đánh giá lỗi công nghiệp thật. [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

## Thực hành Colab

### Ô 1 – Hai mẫu số khác nhau

Python chuẩn. Đếm ảnh và pixel trên dữ liệu mô phỏng.

```python
print("FPR ảnh", 5 / 100)
print("FPR pixel", 11 / 6400)
print("IoU", 3 / (4 + 4 - 3))
```

```text
FPR ảnh 0.05
FPR pixel 0.00171875
IoU 0.6
```

### Ô 2 – Chia gốc và sinh lỗi có mask

Dùng NumPy và scikit-learn có sẵn trong Colab. Seed 73 cho thứ tự ảnh và 74 cho ô lỗi.

```python
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
clean = digits.images[digits.target == 0] / 16
rng = np.random.default_rng(73)
train, dev, test = np.split(clean[rng.permutation(len(clean))], [100, 139])
fault_rng = np.random.default_rng(74)
corners = [(0, 0), (0, 6), (6, 0), (6, 6)]


def make_faults(images):
    damaged = images.copy()
    masks = np.zeros_like(damaged, dtype=bool)
    for idx in range(len(images)):
        r, c = corners[fault_rng.integers(len(corners))]
        masks[idx, r:r + 2, c:c + 2] = True
    damaged[masks] = 1 - damaged[masks]
    return damaged, masks


train_faults, _ = make_faults(train)
test_faults, masks = make_faults(test)
print(len(train), len(dev), len(test), masks.shape)
```

```text
100 39 39 (39, 8, 8)
```

### Ô 3 – So hai điểm và chấm vị trí

Sau ô 2. Logistic nhận pixel phẳng. Điểm một lớp theo lưới. Pixel mask dùng cùng ngưỡng đã chọn từ max validation.

```python
from sklearn.linear_model import LogisticRegression

center, scale = train.mean(0), train.std(0) + 0.15


def anomaly_map(images):
    return np.abs(images - center) / scale


model = LogisticRegression(max_iter=500).fit(
    np.concatenate([train, train_faults]).reshape(-1, 64),
    np.repeat([0, 1], len(train)),
)


def logistic_score(images):
    return model.predict_proba(images.reshape(-1, 64))[:, 1]


def max_score(images):
    return anomaly_map(images).max(axis=(1, 2))


for name, score in (("mot_lop", max_score), ("co_nhan", logistic_score)):
    threshold = np.quantile(score(dev), 0.95, method="higher")
    fpr = (score(test) > threshold).mean()
    recall = (score(test_faults) > threshold).mean()
    print(name, "FPR", round(float(fpr), 3),
          "recall", round(float(recall), 3))

threshold = np.quantile(max_score(dev), 0.95, method="higher")
estimated = anomaly_map(test_faults) > threshold
intersection = (estimated & masks).sum(axis=(1, 2))
union = (estimated | masks).sum(axis=(1, 2))
print("IoU", round(float((intersection / union).mean()), 3))
print("FPR pixel", round(float((anomaly_map(test) > threshold).mean()), 3))
```

```text
mot_lop FPR 0.0 recall 1.0
co_nhan FPR 0.026 recall 1.0
IoU 0.955
FPR pixel 0.0
```

Cả hai tìm đủ 39 ảnh lỗi mô phỏng. Bộ có nhãn báo nhầm 1 trong 39 ảnh tốt. Ô lỗi nằm ở góc và có tương phản mạnh, nên kết quả cần được kiểm tra lại khi vị trí và độ rõ của lỗi thay đổi.

## Lỗi thường gặp

- Hiệu chỉnh ngưỡng sau khi xem ảnh lỗi test. Giữ tách validation từ đầu.
- Báo FPR pixel thấp rồi kết luận ít ảnh báo nhầm. Một đốm nhỏ có thể làm cả ảnh bật cảnh báo.
- Coi ảnh khác ánh sáng là hàng lỗi. Lập nhóm điều kiện chụp và đối chiếu bằng nhãn thật.

## Ứng dụng thực tế

- Lọc ảnh có dấu hiệu lạ trên dây chuyền đóng gói.
- Cảnh báo bản in có vệt thừa để người kiểm tra duyệt.

## Tóm tắt

- Hai phương pháp dùng cùng ảnh test nhưng khác nguồn tín hiệu train.
- Tách báo nhầm ảnh khỏi báo nhầm pixel.
- Chọn ngưỡng trước test và giữ số mẫu từng nhóm.

```text
Ảnh tốt → mẫu tham chiếu → bản đồ → điểm ảnh
Ảnh tốt + lỗi → phân loại → điểm ảnh → FPR và recall
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** One-class trong bài fit trên gì?

- A. Ảnh tốt
- B. Chỉ ảnh lỗi
- C. Frame có nhãn test
- D. Tên file

**Câu 2.** Bản đồ bất thường có gì?

- A. Một mã album
- B. Điểm theo vị trí
- C. Một trục thời gian
- D. Số ca trong lô

**Câu 3.** Logistic trong bài dùng ảnh nào khi fit?

- A. Chỉ test
- B. Chỉ validation
- C. Tốt và lỗi mô phỏng từ train
- D. Chỉ tập tốt

**Câu 4.** FPR ảnh mẫu số là gì?

- A. Số pixel
- B. Tất cả lỗi
- C. Số vị trí
- D. Số ảnh thật tốt

### Vận dụng

**Câu 5.** 5 ảnh tốt báo nhầm trong 100. FPR?

- A. 0,05
- B. 0,95
- C. 5
- D. 1

**Câu 6.** Điểm max của bản đồ [0,2; 1,5; 0,7]?

- A. 0,2
- B. 1,5
- C. 0,7
- D. 2,4

**Câu 7.** Giao 3, hợp 5. IoU?

- A. 0,4
- B. 0,75
- C. 0,6
- D. 3

**Câu 8.** Một ảnh có một pixel báo sai. Nếu điểm ảnh là max thì có thể xảy ra gì?

- A. Ảnh chắc chắn tốt
- B. Đổi nhãn test
- C. FPR ảnh bằng FPR pixel
- D. Ảnh bị báo nhầm

### Phân tích

**Câu 9.** Đảo màu tạo lỗi rõ nhưng test thật có vết nứt mờ. Kết luận nào hợp lý?

- A. Cần test lỗi thật
- B. Điểm giữ nguyên chắc chắn
- C. Không cần validation
- D. Không cần nhãn vùng

**Câu 10.** Hai mẫu tốt khác nhau do vị trí đặt vật. Nên kiểm tra gì?

- A. Seed duy nhất
- B. Căn chỉnh và lỗi theo nhóm vị trí
- C. Chỉ tên tệp
- D. Chỉ chuẩn IoU

## Bài tập thực hành

### Bài 1 – Cơ bản

Giả sử 8 ảnh lỗi được tìm đúng trong 10 ảnh lỗi. Tính recall. Giữ tên đại lượng rõ.

```python
detected, faults = 8, 10
# TODO: tính recall lỗi
```

### Bài 2 – Trung bình

Chọn một lớp trong MVTec AD như bottle. Huấn luyện mẫu từ train/good, giữ kiểu lỗi và mask ở test. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)

```python
from pathlib import Path
root = Path('bottle')
# TODO: chọn ảnh tốt validation và đọc test theo thư mục lỗi
```

### Bài 3 – Thử thách

Thử thay ánh sáng và so ảnh thật tốt trước/sau. Tiêu chí gồm cùng vật, số ảnh theo nhóm và một kết quả cho biết mức báo nhầm đổi ra sao.

```python
groups = []
# TODO: báo FPR theo điều kiện chụp
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Học một lớp dùng gì? | Ảnh bình thường. |
| Điểm pixel chuyển thành điểm ảnh thế nào? | Có thể lấy max hoặc phân vị. |
| FPR ảnh chia cho gì? | Số ảnh tốt. |
| IoU cần gì? | Mask dự đoán và mask chuẩn. |
| Ngưỡng chọn ở đâu? | Validation. |

## Đọc thêm và câu hỏi chuyển bài

Nếu số pixel trên vật, chất lượng nhãn và nguồn dữ liệu cùng thay đổi, ta kiểm tra tổng quát hóa thế nào? [Ứng dụng nhiều loại ảnh](bai_cv7.04_ung_dung_nhieu_loai_anh.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Phương pháp học phân bố bình thường. B, C và D sai giao thức.
2. **B**. Mỗi pixel có điểm. A, C, D không định vị.
3. **C**. Dùng hai nhãn lớp. A và B sai tập, D thiếu lớp lỗi.
4. **D**. Tỷ lệ báo nhầm trên ảnh tốt. A, B, C sai đơn vị hoặc nhóm.
5. **A**. 5/100. B là phần còn lại, C chưa chia, D sai tỷ lệ.
6. **B**. Giữ điểm cao nhất. A là nhỏ nhất, C là giữa, D là tổng.
7. **C**. 3/5. A là phần bù, B dùng mẫu 4, D mới đếm giao.
8. **D**. Một pixel vượt ngưỡng đủ bật cảnh báo. A, B, C không suy ra.
9. **A**. Kiểu lỗi khác ảnh hưởng kết quả. B, C và D bỏ kiểm chứng.
10. **B**. Mẫu trung bình nhạy với lệch vị trí. A, C, D không khoanh nguyên nhân.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Recall lỗi là 0,8.

```python
assert detected / faults == 0.8
```

#### Bài 2 – Trung bình

Dùng ảnh cùng lưới, giữ tỷ lệ và căn vật nếu cần. Chấm FPR ảnh, recall ảnh lỗi và IoU trên mask chuẩn. Bản đồ trung bình chỉ là baseline đơn giản.

#### Bài 3 – Thử thách

Chụp có đối chứng hoặc mô phỏng độ sáng trên ảnh tách sẵn. Giữ ngưỡng gốc, ghi drift và chọn dữ liệu cần gán nhãn bổ sung.
