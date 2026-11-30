# Bài CV7.4 – Ứng dụng nhiều loại ảnh

> **CV7 · 2 buổi** · Buổi 1 chọn miền ảnh và đọc nguồn nhãn. Buổi 2 đo tác động độ phân giải và phân tích sai lệch dữ liệu.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Mô tả kích thước ảnh, kênh màu, nguồn nhãn và đơn vị thu ảnh.
- Đo tác động giảm độ phân giải trong một bài toán ảnh kính hiển vi.
- Phân biệt phép thử giảm mẫu với kiểm tra chuyển nguồn thật.

## Ôn nhanh kiến thức cần có

CV1.8 học lấy mẫu, CV2.8 chia tập ảnh, CV6.7 đọc thay đổi miền.

## Mở đầu

Một nhóm học phân loại ảnh tế bào từ ảnh nhỏ, rồi muốn dùng cùng mô hình ở phòng khác. Ảnh mới có thể khác kích thước, màu do quy trình nhuộm và hệ camera khác. Điểm cao trên bộ ảnh ban đầu chưa cho biết nguyên nhân khi sang thiết bị mới.

## Trực giác

Nếu xem ảnh thu nhỏ của một con tem, ta vẫn nhận ra màu chính nhưng có thể mất đường nét nhỏ. Phóng to ảnh thu nhỏ chỉ làm lưới lớn hơn. Kiểu giấy, đèn và máy chụp vẫn có thể làm màu đổi dù độ phân giải giống nhau.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Spatial resolution | Độ phân giải không gian | Mức chi tiết có thể phân biệt trong ảnh. | 28 × 28 pixel là kích thước lưới, còn µm/pixel cần hiệu chuẩn. |
| Downsampling | Giảm mẫu | Đưa ảnh về lưới nhỏ hơn sau tổng hợp cục bộ. | Từ 28 × 28 xuống 7 × 7. |
| Label provenance | Nguồn gốc nhãn | Ai gán, dựa vào dữ liệu và quy tắc nào. | Nhãn loại tế bào từ bộ dữ liệu gốc. |
| Group split | Chia theo nhóm nguồn | Giữ ảnh liên quan trong cùng tập. | Theo tiêu bản, bệnh nhân hoặc phòng thu nếu có ID. |
| Paired evaluation | Đánh giá theo cặp | So hai biến thể của cùng mẫu. | Cùng test, ảnh gốc và ảnh giảm nét. |

### Chọn miền và nguồn nhãn

| Miền | Đơn vị nhóm hữu ích | Yếu tố cần ghi |
|---|---|---|
| Vệ tinh | Vùng, cảnh chụp, thời gian | Mét/pixel, băng phổ, mây, cách tạo nhãn lớp phủ. |
| Ảnh kính hiển vi | Cá thể, tiêu bản, phòng thu | Độ phóng đại, màu, thiết bị, người/nguồn gán nhãn. |
| Kiểm định công nghiệp | Lô, dây chuyền, ca chụp | Đèn, góc đặt, chuẩn ngoại quan, nhóm lỗi hiếm. |

Bài chọn BloodMNIST, bộ ảnh RGB đã cắt và thu về 28 × 28 pixel với tám lớp tế bào. Dùng split công bố của MedMNIST để so độ phân giải. Tệp NPZ không cung cấp ID người trong các mảng ảnh và nhãn, vì vậy bài này không xác nhận độc lập theo người hay theo phòng thu. Kết quả dùng để học phương pháp đánh giá mô hình ảnh. [MedMNIST và nguồn BloodMNIST](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py) · [Bài báo MedMNIST](https://arxiv.org/abs/2110.14795)

Một ảnh 28 × 28 có 784 vị trí không gian. Giảm về 7 × 7 còn 49, tức còn 1/16 số vị trí. Mỗi kênh cũng thay đổi theo lưới này. Thực hành dùng feature cố định 14 × 14 × 3. Mô hình học ảnh gốc rồi chấm trên cùng ID test ở hai điều kiện. Nếu accuracy gốc là 0,8 và ảnh giảm nét là 0,65, mức giảm tuyệt đối là 0,15 hay 15 điểm phần trăm. Khi đưa sang nguồn thật, mượn thêm ID tiêu bản và tập ngoài nguồn được gán nhãn theo cùng quy tắc.

## Thực hành Colab

### Ô 1 – Đọc tập ảnh thật

Dùng NumPy và OpenCV. Tải bloodmnist.npz chính thức hoặc đặt tệp trong thư mục Colab. Dùng các split có sẵn. Bài dùng tệp 28 px. [Tệp BloodMNIST](https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1)

```python
from pathlib import Path
from urllib.request import urlretrieve

import cv2 as cv
import numpy as np

source = Path("bloodmnist.npz")
if not source.is_file():
    base = "https://zenodo.org/records/10519652/files/"
    urlretrieve(base + "bloodmnist.npz?download=1", source)
with np.load(source, allow_pickle=False) as data:
    train, labels = data["train_images"], data["train_labels"].ravel()
    test, truth = data["test_images"], data["test_labels"].ravel()
print(train.shape, test.shape, len(set(truth)))
```

```text
(11959, 28, 28, 3) (3421, 28, 28, 3) 8
```

### Ô 2 – Dùng cùng đầu đọc cho hai độ phân giải

Sau ô 1. Fit logistic trên 3.000 ảnh train chọn bằng seed 74. Xuống 7 px rồi đưa lên 14 px ở kịch bản giảm nét. Không fit lại khi đổi test.

```python
from sklearn.linear_model import LogisticRegression


def features(images, lower=False):
    rows = []
    for image in images:
        if lower:
            image = cv.resize(image, (7, 7), interpolation=cv.INTER_AREA)
        method = cv.INTER_LINEAR if lower else cv.INTER_AREA
        feature = cv.resize(image, (14, 14), interpolation=method)
        rows.append(feature.ravel())
    return np.asarray(rows, dtype=np.float32) / 255


rng = np.random.default_rng(74)
indices = rng.choice(len(train), 3000, replace=False)
classifier = LogisticRegression(C=0.8, max_iter=1200, tol=1e-3)
classifier.fit(features(train[indices]), labels[indices])
clean_pred = classifier.predict(features(test))
lower_pred = classifier.predict(features(test, lower=True))
print(len(indices), len(truth))
```

```text
3000 3421
```

### Ô 3 – Đọc độ chính xác theo lớp

Chạy sau ô 2. Mỗi dòng gồm ID lớp, số ảnh, accuracy gốc và accuracy giảm nét. Đọc chênh theo cùng mẫu số.

```python
def accuracy(truth, pred):
    return round(float(np.mean(truth == pred)), 3)


print("chung", accuracy(truth, clean_pred), accuracy(truth, lower_pred))
for label in sorted(set(truth)):
    keep = truth == label
    print(int(label), int(keep.sum()), accuracy(truth[keep], clean_pred[keep]),
          accuracy(truth[keep], lower_pred[keep]))
```

```text
chung 0.773 0.685
0 244 0.59 0.07
1 624 0.917 0.861
2 311 0.772 0.688
3 579 0.625 0.642
4 243 0.786 0.016
5 284 0.475 0.447
6 666 0.809 0.91
7 470 0.983 0.989
```

Kết quả mẫu với scikit-learn 1.6.1 và seed 74. Accuracy chung giảm 8,8 điểm phần trăm, trong khi lớp ID 4 giảm 77,0 điểm phần trăm trên 243 ảnh. Một số lớp tăng điểm. Đọc riêng các lớp trước khi kết luận tác động của giảm mẫu.

## Lỗi thường gặp

- Gọi 28 pixel là độ phân giải vật lý. Muốn đo kích thước thật cần thang và nguồn hiệu chuẩn.
- So hai độ phân giải trên hai tập ảnh khác nhau. Giữ cùng ID khi cô lập tác động giảm mẫu.
- Báo một điểm chung và bỏ lớp hiếm hoặc nguồn thu. In số ảnh và điểm từng nhóm.

## Ứng dụng thực tế

- Phân lớp ảnh kính hiển vi trong nghiên cứu dữ liệu mẫu.
- Theo dõi thay đổi độ phân giải của ảnh vệ tinh khi so lớp phủ đất.

## Tóm tắt

- Ghi phương thức tạo ảnh, nguồn nhãn và nhóm thu thập.
- Đo giảm độ phân giải trên cùng ảnh.
- Kiểm chứng ngoài nguồn cần dữ liệu độc lập có thông tin nguồn.

```text
Miền ảnh → lưới và nguồn nhãn → split → test gốc / giảm mẫu → bảng theo lớp
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Kích thước 28 × 28 cho biết gì?

- A. Số hàng và cột pixel
- B. Kích thước thật chắc chắn
- C. Số lớp
- D. FPS

**Câu 2.** Nguồn gốc nhãn ghi gì?

- A. Chỉ tên file
- B. Ai/cách gán và tiêu chí
- C. Tốc độ GPU
- D. Chỉ số epoch

**Câu 3.** So ảnh theo cặp nghĩa là?

- A. Hai tập không có ảnh chung
- B. Hai nhãn khác nhau
- C. Cùng ảnh gốc ở hai điều kiện
- D. Hai thư mục bất kỳ

**Câu 4.** Chia ảnh kính hiển vi theo nhóm thích hợp nào?

- A. Pixel
- B. Kênh RGB
- C. Thứ tự ngẫu nhiên từng crop
- D. Người hoặc tiêu bản khi có ID

### Vận dụng

**Câu 5.** 28 × 28 có bao nhiêu vị trí?

- A. 784
- B. 56
- C. 28
- D. 2352

**Câu 6.** 7 × 7 còn tỷ phần vị trí nào so với 28 × 28?

- A. 1/4
- B. 1/16
- C. 1/2
- D. 1/8

**Câu 7.** Accuracy 0,80 thành 0,65 giảm bao nhiêu điểm phần trăm?

- A. 5
- B. 10
- C. 15
- D. 65

**Câu 8.** Test có 20 ảnh lớp hiếm và đúng 12. Accuracy lớp?

- A. 0,12
- B. 0,4
- C. 1
- D. 0,6

### Phân tích

**Câu 9.** Upscale từ 7 lên 14 có phục hồi mọi nét không?

- A. Các nét đã mất cần thông tin bổ sung
- B. Có luôn
- C. Có nếu seed cố định
- D. Có nếu tăng epoch

**Câu 10.** Thiếu ID đối tượng trong tệp benchmark. Kết luận nào phù hợp?

- A. Độc lập theo người chắc chắn
- B. Chưa kiểm chứng được chia theo người từ tệp này
- C. Tự coi tất cả cùng người
- D. Phải bỏ mọi ảnh

## Bài tập thực hành

### Bài 1 – Cơ bản

Tính tỷ phần vị trí còn lại khi giảm từ 28 × 28 xuống 14 × 14.

```python
original, smaller = 28, 14
# TODO: tính tỷ phần theo hai chiều
```

### Bài 2 – Trung bình

Trên BloodMNIST, chọn lớp có điểm giảm lớn nhất rồi vẽ hai ảnh sai mới phát sinh ở điều kiện 7 px. [MedMNIST](https://medmnist.com/)

```python
wrong_after = (clean_pred == truth) & (lower_pred != truth)
# TODO: đếm theo lớp và vẽ mẫu gốc cạnh mẫu giảm nét
```

### Bài 3 – Thử thách

Thiết kế kiểm thử trên một miền khác như ảnh vệ tinh. Tiêu chí gồm mô tả đơn vị vật lý, quy trình nhãn, nhóm giữ riêng và sai số theo nhóm.

```python
manifest = []
# TODO: ghi nhóm vùng, ngày chụp, băng phổ và nguồn nhãn
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Lưới pixel có nói được µm/pixel không? | Cần hiệu chuẩn. |
| Thế nào là nhóm nguồn? | Mẫu chung tiêu bản, thiết bị, vùng hoặc lô. |
| Downsampling ảnh tác động gì? | Bỏ bớt vị trí và chi tiết. |
| Accuracy theo lớp dùng mẫu số nào? | Số ảnh lớp đó. |
| Đo chuyển nguồn cần gì? | Tập độc lập ngoài nguồn đã fit. |

## Đọc thêm và câu hỏi chuyển bài

Khi mang cùng một mô hình ảnh qua runtime khác, làm sao biết hộp và điểm còn tương đương? [Đóng gói mô hình và kiểm tra tương đương](bai_cv7.05_dong_goi_kiem_tra_tuong_duong.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Hai số là lưới ảnh. B cần hiệu chuẩn, C và D khác đại lượng.
2. **B**. Nhãn cần truy được cách hình thành. A, C, D không đủ.
3. **C**. Giữ nguồn ảnh để cô lập biến đổi. A, B, D không giữ cặp.
4. **D**. Nhóm theo nguồn giảm rò rỉ. A, B, C không giữ liên hệ.
5. **A**. 28×28=784. B cộng, C lấy một trục, D nhân thêm kênh.
6. **B**. Mỗi trục giảm 4, diện tích lưới giảm 16. Ba đáp án kia sai số trục.
7. **C**. Hiệu 0,15 bằng 15 điểm phần trăm. Các mức còn lại không bằng hiệu.
8. **D**. 12/20=0,6. A dùng sai mẫu, B phần sai, C cần đúng hết.
9. **A**. Nội suy chỉ dùng dữ liệu có sẵn. B, C, D không bảo đảm khôi phục.
10. **B**. Báo giới hạn metadata. A, C suy đoán và D không cần cho phép thử theo cặp.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Tỷ phần là (14/28)² = 1/4.

```python
assert (smaller / original) ** 2 == 0.25
```

#### Bài 2 – Trung bình

Tách nguyên nhân gợi ý như mất biên hoặc thay sắc độ khỏi khẳng định y sinh. Đưa mã chỉ số ảnh và nhãn chuẩn vào bảng.

#### Bài 3 – Thử thách

Dùng split theo vùng thay cho chia ngẫu nhiên crop liền nhau. Nếu muốn giảm độ phân giải, so biến thể cùng ảnh trước, rồi chấm trên vùng mới ở bước khác.
