# Bài CV5.2 – Hiệu chuẩn và khử méo ống kính

> **CV5 · 2 buổi** · Buổi 1 tìm góc bàn cờ và hiệu chuẩn. Buổi 2 kiểm tra ảnh giữ lại và residual theo vùng.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Chuẩn bị điểm 3D và tìm đúng góc trong bàn cờ.
- Hiệu chuẩn K và hệ số méo từ nhiều tư thế.
- Đọc RMSE chiếu lại theo ảnh và phân tích sai số ở rìa.

## Ôn nhanh kiến thức cần có

CV5.1 chiếu từ hệ bàn cờ qua camera sang pixel. CV1.5 trình bày đổi lưới ảnh và nội suy. CV1.11 giới thiệu biến đổi mặt phẳng.

## Mở đầu

Cùng một mép cửa xuất hiện thẳng giữa ảnh nhưng cong ở gần góc. Kỹ thuật viên muốn khử méo trước khi đo. Họ chụp bàn cờ để có các điểm cách đều và biết chính xác điểm nào ở hàng, cột nào.

## Trực giác

Coi bàn cờ như một chiếc thước gồm nhiều dấu mốc. Mỗi lần nghiêng thước, hình chiếu đổi theo phối cảnh. Nếu các mốc luôn lệch có hệ thống ở góc ảnh, ta có thêm bằng chứng về tác động của ống kính.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Calibration | Hiệu chuẩn | Ước lượng K và mô hình méo từ dữ liệu có hình học biết trước. | Dùng nhiều ảnh bàn cờ. |
| Radial distortion | Méo xuyên tâm | Vị trí lệch theo hướng gần hoặc xa tâm. | Hàng góc bị uốn gần mép. |
| Tangential distortion | Méo tiếp tuyến | Thành phần lệch do hệ thấu kính không đồng trục lý tưởng. | Hai phía ảnh lệch khác nhau. |
| Reprojection residual | Sai lệch chiếu lại | Vectơ từ điểm quan sát tới điểm dự đoán trên ảnh. | (3,4) pixel. |
| Undistortion | Khử méo | Ánh xạ pixel sang lưới camera lý tưởng. | Mép cửa trở lại gần thẳng. |

### Dữ liệu bàn cờ

Đếm **góc trong**, theo thứ tự (số cột, số hàng). Bàn có 10 × 7 ô cho mẫu (9,6). Đặt mọi điểm chuẩn trên Z = 0. Với ô 25 mm thì điểm ở cột 2, hàng 1 là (50,25,0) mm. Chiều dài ô chi phối đơn vị t. Bài dùng ảnh mẫu với cạnh ô = 1 đơn vị ô vì chưa có phép đo vật lý của bàn trong bộ ảnh.

Chụp ở nhiều góc nghiêng, khoảng cách và vị trí khác nhau để bàn đi qua cả mép ảnh. Giữ camera, focus, zoom và độ phân giải cố định. Mỗi ảnh có một cặp R,t riêng. Cả tập dùng chung K và hệ số méo. Giữ một số ảnh độc lập để kiểm tra. Trên ảnh giữ lại, ước lượng tư thế từ một nhóm góc rồi chấm nhóm góc còn lại. [Mô hình hiệu chuẩn Zhang](https://courses.cs.duke.edu/spring19/compsci527/papers/Zhang.pdf) · [OpenCV Calib3d](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

### Mô hình và thước đo

Với tia chuẩn hóa (x,y), đặt $r^2=x^2+y^2$. Giản lược chỉ giữ hệ số méo xuyên tâm $k_1$, nhân cả hai tọa độ với $1+k_1r^2$. Các số đều không đơn vị. Chẳng hạn x = 0,5, y = 0, $k_1=0,2$ thì hệ số là 1,05 và x sau méo là 0,525. Với fₓ = 800 px, độ lệch ngang là 20 px. OpenCV có thêm các hệ số xuyên tâm và tiếp tuyến. Với vật lý ống kính góc rộng, chọn đúng họ mô hình theo tài liệu camera.

RMSE chiếu lại là căn bậc hai của trung bình bình phương khoảng cách Euclid giữa góc chiếu và góc quan sát. Hai residual có độ dài 0 và 5 px cho RMSE $\sqrt{(0^2+5^2)/2}\approx3,54$ px. Tính chỉ số theo từng ảnh và nhóm góc. Trong bài, rìa là phần ngoài dải trung tâm 60% ở ít nhất một trục. Kết quả ở rìa cần kèm số góc.

Khi dùng cv.undistort với K mới, pixel đầu ra đi với K mới. Khi cắt thêm ROI, trừ offset crop khỏi điểm chính trước khi chiếu tiếp. Nếu chỉ cần khử méo một vài tọa độ, dùng cv.undistortPoints. Tùy tham số P, đầu ra là tia chuẩn hóa hoặc pixel.

## Thực hành Colab

### Ô 1 – Tính RMSE của hai góc

Chạy độc lập bằng Python chuẩn. Dùng hai cặp điểm tự tạo.

```python
from math import sqrt


def reprojection_rmse(observed, projected):
    # Gộp hai trục vào khoảng cách của mỗi điểm.
    squared = [(u - x) ** 2 + (v - y) ** 2
               for (u, v), (x, y) in zip(observed, projected, strict=True)]
    return sqrt(sum(squared) / len(squared)) if squared else None


print(f"{reprojection_rmse([(10, 10), (20, 20)],
                            [(10, 10), (23, 24)]):.3f}")
```

```text
3.536
```

### Ô 2 – Tải ảnh bàn cờ và lấy góc

Dùng NumPy, OpenCV có sẵn trên Colab và Internet để tải 13 ảnh mẫu OpenCV (left01–left09, left11–left14). Giữ cùng kích thước ảnh và bỏ ảnh không phát hiện đủ góc. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data) · [Script calibrate.py](https://github.com/opencv/opencv/blob/4.x/samples/python/calibrate.py)

```python
from urllib.request import urlopen

import cv2 as cv
import numpy as np

base = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
pattern = (9, 6)
board = np.zeros((54, 3), np.float32)
board[:, :2] = [(x, y) for y in range(6) for x in range(9)]
views = []
size = None
criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
for index in range(1, 15):
    if index == 10:
        continue
    name = f"left{index:02}.jpg"
    with urlopen(base + name, timeout=30) as response:
        raw = np.frombuffer(response.read(), np.uint8)
    gray = cv.imdecode(raw, cv.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Không đọc được {name}")
    width_height = gray.shape[::-1]
    ok, corners = cv.findChessboardCorners(gray, pattern)
    if ok:
        if size is not None and size != width_height:
            raise ValueError("Ảnh bàn cờ có kích thước khác nhau")
        size = width_height
        refined = cv.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        views.append((name, gray, refined))

if len(views) < 8:
    raise ValueError("Cần ít nhất 8 ảnh đủ góc cho giao thức minh họa")
print(size, len(views), views[0][2].shape)
```

```text
(640, 480) 13 (54, 1, 2)
```

### Ô 3 – Fit K và khử méo một ảnh

Chạy sau ô 2. Giữ lại mỗi ảnh thứ 4 theo thứ tự đã phát hiện. In kích thước K và bản ảnh đã khử méo. Giá trị fit phụ thuộc ảnh phát hiện được và phiên bản thư viện.

```python
train = [view for i, view in enumerate(views) if i % 4 != 0]
holdout = [view for i, view in enumerate(views) if i % 4 == 0]
rms, k, distortion, rotations, translations = cv.calibrateCamera(
    [board] * len(train), [v[2] for v in train], size, None, None
)
training_rows = []
for (name, _, corners), r, t in zip(train, rotations, translations):
    reprojected, _ = cv.projectPoints(board, r, t, k, distortion)
    error = reprojection_rmse(
        corners.reshape(-1, 2), reprojected.reshape(-1, 2)
    )
    training_rows.append((name, round(error, 3)))

gray = holdout[0][1]
undistorted = cv.undistort(gray, k, distortion)
print(k.shape, undistorted.shape, round(rms, 3))
print(training_rows)
```

```text
(3, 3) (480, 640) 0.196
```

### Ô 4 – Chấm góc ngoài phần dùng fit tư thế

Chạy sau ô 1–3. Góc có chỉ số chẵn dùng tìm tư thế ảnh giữ lại. Chấm góc chỉ số lẻ và tách giữa/rìa theo vị trí góc quan sát.

```python
w, h = size
for name, _, corners in holdout:
    known = np.ascontiguousarray(corners[::2])
    ok, r, t = cv.solvePnP(board[::2].copy(), known, k, distortion)
    if not ok:
        print(name, "không tìm được tư thế")
        continue
    predicted, _ = cv.projectPoints(board[1::2].copy(), r, t, k, distortion)
    observed = corners[1::2, 0]
    xy = predicted[:, 0]
    edge = ((observed[:, 0] < 0.2 * w) | (observed[:, 0] > 0.8 * w)
            | (observed[:, 1] < 0.2 * h) | (observed[:, 1] > 0.8 * h))
    groups = [("tất cả", np.ones(len(edge), dtype=bool)),
              ("giữa", ~edge), ("rìa", edge)]
    for label, mask in groups:
        e = reprojection_rmse(observed[mask], xy[mask])
        print(name, label, int(mask.sum()), None if e is None else round(e, 3))
```

```text
left01.jpg tất cả 27 0.198
left01.jpg giữa 21 0.2
left01.jpg rìa 6 0.189
```

Ví dụ trên trích ba dòng đầu khi chạy với OpenCV 4.12. Ảnh left09 chỉ có một góc rìa trong nhóm chấm. Muốn kết luận về sai số ở rìa, cần xem cả số góc và kết quả trên các ảnh khác.

## Lỗi thường gặp

- Nhập số ô thay cho số góc trong. Vẽ các góc đã tìm và đếm lại theo hàng.
- Chụp cả tập ở một góc với bàn cờ luôn giữa ảnh. Thêm ảnh nghiêng, gần mép và ở khoảng cách khác.
- Báo một giá trị RMSE cho cả tập. Xem bảng theo ảnh và kiểm tra nhóm rìa có bao nhiêu điểm.

## Ứng dụng thực tế

- Khử méo ảnh trước khi đo kích thước sản phẩm.
- Hiệu chuẩn thiết bị quay để đặt vật thể ảo lên phối cảnh thật.

## Tóm tắt

- Dùng góc bàn cờ có tọa độ mặt phẳng biết trước.
- Fit K và hệ số méo chung, tư thế riêng theo ảnh.
- Giữ ảnh độc lập, chấm residual theo ảnh và vùng.

```text
Ảnh bàn cờ → góc trong → fit K, méo → khử méo
                   └→ ảnh giữ lại → residual giữa và rìa
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Mẫu (9,6) truyền cho OpenCV đếm gì?

- A. Số ô vuông
- B. Số góc trong theo cột và hàng
- C. Tỉ lệ ảnh
- D. Số pixel

**Câu 2.** Khi hiệu chuẩn một camera cố định, đại lượng nào đổi theo từng ảnh?

- A. K
- B. Cỡ ô bàn
- C. Tư thế bàn
- D. Độ phân giải

**Câu 3.** Độ dài residual thường có đơn vị nào?

- A. mm
- B. mét
- C. giây
- D. pixel

**Câu 4.** Méo xuyên tâm thay đổi theo yếu tố nào?

- A. Khoảng cách chuẩn hóa tới tâm
- B. Tên ảnh
- C. Chỉ số lô
- D. Đơn vị ô cờ

### Vận dụng

**Câu 5.** Ô 25 mm, cột 2 và hàng 1 cho điểm nào?

- A. (25,50,0)
- B. (50,25,0)
- C. (2,1,0) mm
- D. (50,25,25)

**Câu 6.** Residual (3,4) dài bao nhiêu?

- A. 7
- B. 12
- C. 5
- D. 25

**Câu 7.** Hai độ dài 0 và 5 cho RMSE xấp xỉ bao nhiêu?

- A. 2,5
- B. 5
- C. 12,5
- D. 3,54

**Câu 8.** x=0,5, y=0, k₁=0,2. x sau méo đơn giản?

- A. 0,525
- B. 0,55
- C. 0,25
- D. 0,5

### Phân tích

**Câu 9.** RMSE trung tâm thấp, nhóm rìa có 0 điểm. Kết luận nào đúng?

- A. Rìa hoàn hảo
- B. Cần ảnh có góc ở rìa
- C. K chắc chắn đúng
- D. Không cần kiểm tra nữa

**Câu 10.** Đổi K khi tạo ảnh khử méo rồi dùng K cũ cho pixel mới gây lỗi gì?

- A. Chậm ghi tệp
- B. Thừa cột nhãn
- C. Tia nhìn bị tính sai
- D. Số ảnh train đổi

## Bài tập thực hành

### Bài 1 – Cơ bản

Đổi ví dụ ô 1 thành hai điểm cùng lệch 3 pixel. Dự đoán kết quả trước khi chạy.

```python
observed = [(0, 0), (10, 10)]
# TODO: tạo projected rồi tính RMSE
```

### Bài 2 – Trung bình

Với ảnh bàn cờ OpenCV của ô 2, so hai cấu hình hiệu chuẩn, một cấu hình cho phép méo xuyên tâm bậc cao hơn. Hai cấu hình phải dùng cùng ảnh và điểm chấm. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

```python
flags = [0, cv.CALIB_FIX_K3]
# TODO: fit từng cấu hình và chấm lại đúng tập ảnh giữ lại
```

### Bài 3 – Thử thách

Chụp bàn cờ thật để đánh giá hiệu chuẩn với một vùng ảnh chưa được phủ tốt. Báo sai số và kiểm tra vùng rìa sau khi bổ sung ảnh. Tự chốt tiêu chí về số điểm và đơn vị.

```python
runs = {"ban đầu": [], "bổ sung": []}
# TODO: giữ lại cùng bộ ảnh đánh giá và xuất bảng sai số
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Bàn cờ đếm gì? | Góc trong. |
| Khi ô cờ là 25 mm, t dùng đơn vị gì? | mm. |
| Méo xuyên tâm phụ thuộc gì? | Bán kính từ tâm trong tọa độ chuẩn hóa. |
| RMSE chiếu lại dùng đơn vị gì? | Pixel. |
| ROI bị crop tác động tới gì? | Điểm chính đổi theo offset crop. |

## Đọc thêm và câu hỏi chuyển bài

Khi đã khử méo, dùng phép biến đổi nào để đo trên một mặt bàn phẳng? [Đo trên mặt phẳng và ước lượng tư thế](bai_cv5.03_do_mat_phang_uoc_luong_tu_the.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **B**. Mẫu đếm giao điểm bên trong. A lớn hơn một theo mỗi trục, C và D khác đại lượng.
2. **C**. Tư thế thay đổi khi nghiêng bàn. A, B, D giữ chung trong quy trình.
3. **D**. So hai điểm ở lưới ảnh. Các đơn vị kia thuộc hệ vật lý hoặc thời gian.
4. **A**. Bán kính nằm trong công thức. B, C, D không quyết định méo.
5. **B**. Nhân chỉ số với 25 và Z=0. A đảo trục, C quên scale, D rời mặt phẳng.
6. **C**. Căn 9+16 là 5. A cộng tuyệt đối, B nhân, D chưa lấy căn.
7. **D**. Căn trung bình bình phương. A lấy trung bình thường, B bỏ một điểm, C chưa lấy căn.
8. **A**. Hệ số 1+0,2×0,25=1,05. B dùng r thay r², C bình phương x, D bỏ méo.
9. **B**. Chưa có mẫu để đo rìa. A, C và D đều vượt dữ liệu.
10. **C**. Pixel mới thuộc mô hình lưới mới. A, B, D không mô tả lỗi hình học.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Mỗi bình phương bằng 9. RMSE bằng 3.

```python
assert reprojection_rmse(observed, [(3, 0), (10, 13)]) == 3
```

#### Bài 2 – Trung bình

Gọi lại calibrateCamera với flags tương ứng. Lưu K, méo và bảng ảnh train. Dùng cùng các góc PnP/chấm trong ô 4. Đọc RMSE và số mẫu từng nhóm rồi chọn cấu hình có sai số giữ lại ổn định hơn.

#### Bài 3 – Thử thách

Giữ cố định các ảnh test và độ phân giải. Tăng dữ liệu hiệu chuẩn bằng ảnh có góc gần mép. So số góc rìa và RMSE rìa trên cùng bộ test. Lưu kích thước ô đo thật kèm đơn vị.
