# Bài CV7.2 – Xác minh và nhận diện khuôn mặt

> **CV7 · 2 buổi** · Buổi 1 đọc embedding và phân biệt 1:1 với 1:N. Buổi 2 chọn ngưỡng và kiểm tra trên cặp giữ riêng.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Phân biệt xác minh danh tính đã khai và tìm trong danh sách.
- Tạo embedding từ một khuôn mặt đã căn chỉnh và so bằng cosine.
- Chọn ngưỡng trên validation rồi báo FAR, FRR trên test.

## Ôn nhanh kiến thức cần có

Ôn cosine ở CV6.3, phát hiện hộp ở CV3.1, học đối sánh ở CV6.2 và chia tập ở 1.11.

## Mở đầu

Người dùng mở khóa thiết bị của mình bằng cách xác nhận một tài khoản đã chọn. Ở một hệ khác, ảnh được so với nhiều danh tính đã đăng ký. Hai việc có số lần so và hậu quả nhầm khác nhau.

## Trực giác

Xác minh giống đối chiếu một thẻ với hồ sơ đã nêu. Nhận diện giống tra cả tủ hồ sơ để tìm ứng viên gần nhất. Khi tủ lớn hơn, khả năng tìm thấy một hồ sơ giống tình cờ cũng tăng.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Verification | Xác minh 1:1 | So ảnh thử với danh tính đã khai. | So hai lần chụp của một tài khoản. |
| Identification | Nhận diện 1:N | Tìm ứng viên trong danh sách đã đăng ký. | Xếp cosine với ba hồ sơ. |
| Face embedding | Vectơ đặc trưng khuôn mặt | Biểu diễn để đo tương đồng giữa ảnh mặt. | Vectơ chuẩn hóa so bằng cosine. |
| False Accept Rate | Tỷ lệ chấp nhận nhầm | Phần cặp khác người được chấp nhận. | Một trong bốn cặp khác người. |
| False Reject Rate | Tỷ lệ từ chối nhầm | Phần cặp cùng người bị từ chối. | Hai trong bốn cặp cùng người. |

### Từ ảnh tới điểm

Pipeline đi qua phát hiện mặt, mốc căn chỉnh, crop chuẩn, encoder và so điểm. Có thể huấn luyện bằng phân lớp ID với ràng buộc góc hoặc mục tiêu đối sánh. Cặp cùng người cần gần nhau dù thay đổi ánh sáng hoặc góc. Bài thực hành dùng cosine và quy tắc nhận khi score ≥ ngưỡng. Mô hình SFace trong phần mở rộng là encoder đã học sẵn. Không mặc định ngưỡng từ báo cáo của tác giả cho ảnh khác nguồn. [OpenCV Face Detection and Recognition](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html)

$FAR=FA/N_{\text{khác}}$ và $FRR=FR/N_{\text{cùng}}$. FA là số cặp khác bị nhận và FR là số cặp cùng bị từ chối. Hai mẫu số là số cặp từng loại. Với 4 cặp khác có 1 lỗi và 4 cặp cùng có 2 lỗi, FAR=0,25 và FRR=0,5. Tăng ngưỡng thường làm FAR giảm hoặc giữ nguyên, FRR tăng hoặc giữ nguyên. Báo số cặp kèm tỷ lệ và số lượt không tìm thấy mặt. Nhiều cặp từ cùng một người không tương đương với nhiều người độc lập.

### Thu dữ liệu có sự đồng ý

Phần chính dùng vectơ và điểm mô phỏng. Với bài có ảnh, dùng người tự nguyện biết mục đích, phạm vi sử dụng và thời hạn lưu. Dùng mã giả danh và giữ ảnh, embedding ở nơi được phép. Chia theo người cho train/validation/test khi học mô hình và chọn ngưỡng. Trong mỗi tập đánh giá, ảnh đăng ký và ảnh thử của một người phải đến từ lượt chụp khác. Thêm người chưa đăng ký để đánh giá 1:N mở. Báo top-1 và lỗi chấp nhận người ngoài theo quy mô gallery, thay vì áp trực tiếp FAR 1:1 sang 1:N. Một embedding vẫn có thể dùng để liên kết danh tính.

## Thực hành Colab

### Ô 1 – Xếp ứng viên và từ chối người ngoài

Python chuẩn. Ba vectơ mô phỏng. Tất cả ID là giả.

```python
from math import sqrt


def cosine(a, b):
    norm = sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    return sum(x*y for x, y in zip(a, b, strict=True)) / norm


gallery = {"P01": (1, 0, 0), "P02": (0, 1, 0), "P03": (0, 0, 1)}


def identify(query, threshold):
    scores = {name: cosine(query, v) for name, v in gallery.items()}
    best = max(scores, key=scores.get)
    return (best if scores[best] >= threshold else None, round(scores[best], 3))


for query in ((0.92, 0.15, 0.05), (0.58, 0.58, 0.58)):
    print(identify(query, 0.85))
```

```text
('P01', 0.986)
(None, 0.577)
```

### Ô 2 – Chọn ngưỡng bằng validation, đo trên test

Điểm đã mô phỏng và tách trước. Chọn FRR thấp nhất trong các ngưỡng có FAR validation bằng 0. Khi đồng điểm chọn ngưỡng nhỏ hơn. Số cặp quá ít để ước lượng rủi ro vận hành.

```python
def error_rates(same, different, threshold):
    wrong_accept = sum(score >= threshold for score in different)
    wrong_reject = sum(score < threshold for score in same)
    return wrong_accept / len(different), wrong_reject / len(same)


dev = ([0.91, 0.86, 0.78], [0.72, 0.65, 0.35])
test = ([0.97, 0.82, 0.86, 0.70], [0.89, 0.73, 0.51, 0.22])
candidates = (0.5, 0.7, 0.85, 0.95)
feasible = [t for t in candidates if error_rates(*dev, t)[0] == 0]
threshold = min(feasible, key=lambda t: (error_rates(*dev, t)[1], t))
print(threshold, error_rates(*dev, threshold))
print(error_rates(*test, threshold))
```

```text
0.85 (0.0, 0.3333333333333333)
(0.25, 0.5)
```

### Ô 3 – Tích hợp encoder trên dữ liệu có sự đồng ý

Ô mở rộng. Tải hai model ONNX YuNet 2023mar và SFace 2021dec từ OpenCV Zoo, giữ tên gốc như dưới. Đầu vào là một ảnh BGR của đúng một người. Ghi nhận các lần từ chối vì số mặt khác 1. [OpenCV Zoo](https://github.com/opencv/opencv_zoo)

```python
import cv2 as cv
import numpy as np

detector = cv.FaceDetectorYN.create(
    "face_detection_yunet_2023mar.onnx", "", (320, 320)
)
recognizer = cv.FaceRecognizerSF.create(
    "face_recognition_sface_2021dec.onnx", ""
)


def face_vector(image):
    if image is None or image.size == 0:
        raise ValueError("Ảnh không đọc được")
    h, w = image.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(image)
    if faces is None or len(faces) != 1:
        return None
    aligned = recognizer.alignCrop(image, faces[0])
    vector = recognizer.feature(aligned).ravel()
    return vector / max(float(np.linalg.norm(vector)), 1e-12)
```

## Lỗi thường gặp

- Trộn cặp cùng người vào cả validation và test khi chốt ngưỡng. Tách theo ID trước khi lập cặp.
- Dùng cùng ngưỡng 1:1 để suy ra rủi ro 1:N. Chấm trực tiếp trên gallery và người ngoài.
- Bỏ ảnh không phát hiện mặt khỏi báo cáo. Ghi số lần hệ thống không thể xử lý và mẫu số có điểm.

## Ứng dụng thực tế

- Xác minh tự nguyện trên thiết bị cá nhân.
- Đối chiếu tài khoản do người dùng khai trong môi trường có kiểm soát và có cách xác minh thay thế.

## Tóm tắt

- Xác minh so một hồ sơ, nhận diện xếp nhiều hồ sơ.
- Căn mặt, trích embedding, đo tương đồng và chọn ngưỡng.
- Dùng dữ liệu có sự đồng ý và tách theo người khi chấm.

```text
Ảnh → phát hiện và căn chỉnh → embedding → cosine → xác minh hoặc xếp hạng
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Xác minh 1:1 so với gì?

- A. Một hồ sơ đã khai
- B. Cả ảnh trong kho
- C. Nhiều camera
- D. Một frame trống

**Câu 2.** Embedding dùng làm gì?

- A. Lưu tên file
- B. Đo độ tương đồng
- C. Tạo FPS
- D. Chấm IoU trực tiếp

**Câu 3.** FAR có mẫu số nào?

- A. Cặp cùng người
- B. Tất cả pixel
- C. Cặp khác người
- D. Số epoch

**Câu 4.** 1:N mở cần trường hợp nào?

- A. Chỉ ảnh trùng
- B. Chỉ ảnh không mặt
- C. Chỉ ảnh xám
- D. Người chưa đăng ký

### Vận dụng

**Câu 5.** Một cặp khác được nhận trong 4 cặp khác. FAR?

- A. 0,25
- B. 0,75
- C. 1
- D. 4

**Câu 6.** Hai cặp cùng bị từ chối trên 4. FRR?

- A. 2
- B. 0,5
- C. 0,25
- D. 0

**Câu 7.** Score 0,85 và ngưỡng 0,85. Bài chấp nhận không?

- A. Không
- B. Chỉ nếu ảnh xám
- C. Có
- D. Không xác định

**Câu 8.** Chọn ngưỡng ở đâu?

- A. Test
- B. Trực tiếp sau triển khai
- C. Ảnh trống
- D. Validation

### Phân tích

**Câu 9.** Tăng ngưỡng nhận thì FAR thường?

- A. Giảm hoặc giữ nguyên
- B. Luôn tăng
- C. Nhảy 100%
- D. Thành FRR

**Câu 10.** Hai cặp có chung ảnh thử. Có thể tính như hai người độc lập không?

- A. Có luôn
- B. Cần tính đến phụ thuộc
- C. Có nếu ảnh JPEG
- D. Có nếu khác score

## Bài tập thực hành

### Bài 1 – Cơ bản

Giảm ngưỡng test xuống 0,7 và tính hai tỷ lệ. Đọc đánh đổi.

```python
t = 0.7
# TODO: gọi error_rates và so ngưỡng 0,85
```

### Bài 2 – Trung bình

Tự thu một tập ảnh nhỏ gồm người tự nguyện, có ít nhất hai lượt chụp khác nhau. Ghi nguồn là bộ ảnh tự thu và cách đồng ý. Thử encoder OpenCV, báo các ca không trích được mặt. [OpenCV tutorial](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html)

```python
manifest = []
# TODO: điền ID giả, ảnh, lượt chụp và tập thích hợp
```

### Bài 3 – Thử thách

Đo 1:N khi gallery tăng. Tiêu chí gồm người ngoài, cùng cách chia cặp và số mẫu ở từng cỡ gallery.

```python
sizes = []
# TODO: thiết kế thử nghiệm kích thước gallery và ghi lỗi
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Xác minh so bao nhiêu hồ sơ? | Một. |
| Nhận diện 1:N có thể trả gì? | ID đứng đầu hoặc chưa biết. |
| FAR lỗi phía nào? | Chấp nhận nhầm cặp khác. |
| FRR lỗi phía nào? | Từ chối nhầm cặp cùng. |
| Chia tập theo gì? | Theo người, và tách lượt đăng ký với lượt thử. |

## Đọc thêm và câu hỏi chuyển bài

Nếu chưa có ảnh lỗi để gán nhãn nhưng có nhiều ảnh mẫu bình thường, mô hình có thể học gì? [Phát hiện bất thường trong ảnh](bai_cv7.03_phat_hien_bat_thuong.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. 1:1 có một danh tính ứng viên. B là dạng tìm kiếm, C và D không phải hồ sơ.
2. **B**. Vector biểu diễn dùng để so. A, C và D thuộc dữ liệu hoặc metric khác.
3. **C**. FAR đếm nhận nhầm giữa hai người. A thuộc FRR, B và D khác đơn vị.
4. **D**. Người ngoài kiểm khả năng từ chối. A, B, C không định nghĩa trường hợp đó.
5. **A**. 1/4. B là phần không lỗi, C sai mẫu, D là số cặp.
6. **B**. 2/4. A là số lỗi, C đếm một, D bỏ lỗi.
7. **C**. Quy tắc dùng ≥. A bỏ trường hợp bằng, B và D không liên quan.
8. **D**. Validation phục vụ chọn cấu hình. A làm mất độc lập, B và C thiếu chuẩn.
9. **A**. Khó được nhận hơn. B đảo chiều, C và D sai bản chất.
10. **B**. Chia sẻ nguồn tạo phụ thuộc. A, C, D không giải quyết vấn đề.

### Lời giải thực hành

#### Bài 1 – Cơ bản

FAR thành 0,5, FRR thành 0 vì cặp cùng ở 0,70 vẫn được nhận.

```python
assert error_rates(*test, t) == (0.5, 0.0)
```

#### Bài 2 – Trung bình

Tách các ID chọn ngưỡng khỏi ID test. Tạo cặp cùng/khác từ các lượt đã định. Giữ riêng dữ liệu gốc và không đưa ảnh cá nhân vào báo cáo học tập nếu chưa được phép.

#### Bài 3 – Thử thách

Giữ tập probe và cách chọn ngưỡng. Báo top-1 của người trong gallery và tỷ lệ người ngoài vượt ngưỡng. Tập mô phỏng minh họa cơ chế, còn tập tự nguyện mới đánh giá được ảnh thực.
