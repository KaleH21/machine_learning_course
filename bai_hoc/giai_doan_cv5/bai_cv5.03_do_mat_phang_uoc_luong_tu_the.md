# Bài CV5.3 – Đo trên mặt phẳng và ước lượng tư thế

> **CV5 · 2 buổi** · Buổi 1 đo trên mặt phẳng bằng homography. Buổi 2 tìm tư thế bằng PnP và kiểm tra đơn vị.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Dùng homography đổi pixel sang tọa độ mặt phẳng.
- Ước lượng R và t từ cặp 3D–2D với PnP.
- Phát hiện lỗi đo do điểm rời khỏi mặt phẳng hoặc do sai đơn vị.

## Ôn nhanh kiến thức cần có

Ôn DLT và homography ở CV1.11, phép chiếu ở CV5.1, K và méo ở CV5.2.

## Mở đầu

Bạn cần kiểm tra tấm tem dài 80 mm trên một mặt bàn chụp nghiêng. Một phía của ảnh có nhiều pixel trên mỗi mm hơn phía kia. Khách còn muốn biết hộp phía trên bàn nghiêng bao nhiêu so với camera.

## Trực giác

Dán một tờ lưới lên bàn rồi nhìn nghiêng. Mỗi ô lưới vẫn ứng với một vùng duy nhất trên ảnh. Một điểm ở trên thanh dựng đứng chỉ trùng với ô nếu nhìn dọc cùng một tia. Khi đặt lại ảnh về lưới bàn, điểm trên thanh bị kéo xuống bàn.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Homography | Phép biến đổi đồng hình | Ma trận 3 × 3 ánh xạ điểm giữa hai mặt phẳng trong tọa độ đồng nhất. | Đổi ảnh bàn sang tọa độ mm. |
| Perspective-n-Point | Tìm tư thế từ n điểm | Dùng K và các cặp điểm vật–ảnh để tìm R,t. | Đọc tư thế từ các góc khối có tọa độ biết trước. |
| Degenerate configuration | Cấu hình suy biến | Dữ liệu thiếu hình học để xác định ổn định phép biến đổi. | Bốn mốc cùng hàng. |
| Cheirality | Điều kiện ở trước camera | Các điểm hợp lệ có Z camera dương. | Loại nghiệm đặt cả tấm bảng sau camera. |

### Hướng ánh xạ và điều kiện đo

Gọi H là ma trận từ pixel đã khử méo sang mặt phẳng theo mm. Với $(a,b,c)^T=H(u,v,1)^T$, điểm phẳng là $(a/c,b/c)$. $u,v$ tính theo pixel. $a,b,c$ là tọa độ trung gian có thể nhân chung với một hằng. Sau khi chia, hai tọa độ có đơn vị mm nhờ mốc chuẩn. Ví dụ dùng hàng đầu (2,0,−20), hàng hai (0,2,−10), hàng cuối (0,0,1). Pixel (20,15) thành (20,20) mm. Đo đoạn từ (20,20) đến (50,60) bằng $\sqrt{30^2+40^2}=50$ mm. Với phối cảnh thật, hàng cuối thường có phần tử khác 0 ngoài cột cuối. Ước lượng H từ ít nhất bốn cặp điểm ở vị trí tổng quát, không có ba điểm thẳng hàng trong cấu hình tối thiểu. Dùng nhiều hơn và kiểm tra điểm dư. Gần nơi mẫu số c bằng 0, phép đo rất nhạy với nhiễu.

### Khi cần tìm tư thế

PnP dùng ảnh gốc với K và hệ số méo tương ứng hoặc dùng điểm đã khử méo với nội tham số tương ứng. Thứ tự mốc 3D phải khớp thứ tự 2D. Hướng trả về của OpenCV là từ hệ vật sang hệ camera. Nếu mốc dùng mm thì t cũng theo mm. Bài dùng ít nhất sáu điểm 3D không đồng phẳng với phương pháp ITERATIVE để khởi tạo thuận lợi. Với vật chuẩn phẳng có thể chọn phương pháp dành cho mặt phẳng và kiểm tra các nghiệm cạnh tranh. So độ sâu dương, residual, và nếu có, tư thế trước đó. [OpenCV solvePnP và homography](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

## Thực hành Colab

### Ô 1 – Đo trong hệ tọa độ phẳng

Python chuẩn. H đã biết từ một phép đo mô phỏng. Trả kết quả mm.

```python
from math import dist


def warp(point, h):
    value = (*point, 1)
    a, b, c = (sum(x * y for x, y in zip(row, value)) for row in h)
    if abs(c) < 1e-9:
        raise ValueError("Mẫu số phối cảnh quá nhỏ")
    return a / c, b / c


h = ((2, 0, -20), (0, 2, -10), (0, 0, 1))
a, b = (warp(p, h) for p in ((20, 15), (35, 35)))
print(a, b, dist(a, b))
```

```text
(20.0, 20.0) (50.0, 60.0) 50.0
```

### Ô 2 – Fit homography từ bốn mốc

Sau ô 1. Cần NumPy và OpenCV trên Colab. Mốc ảnh là một tứ giác mô phỏng, mốc bàn là hình chữ nhật 80 × 60 mm.

```python
import cv2 as cv
import numpy as np

pixels = np.float32([[100, 100], [300, 120], [270, 260], [120, 240]])
plane = np.float32([[0, 0], [80, 0], [80, 60], [0, 60]])
pixel_to_plane = cv.getPerspectiveTransform(pixels, plane)
# Chấm một cạnh chuẩn để bắt lỗi đổi chiều H.
p, q = [warp(point, pixel_to_plane) for point in pixels[:2]]
print(round(dist(p, q), 3))
```

```text
80.0
```

### Ô 3 – Phục hồi tư thế khối

Sau ô 2. Dùng các mốc 3D tự tạo theo mm, không thêm nhiễu. Sai số gần 0 là kết quả dự kiến vì dùng đúng mô hình phát sinh.

```python
from itertools import product

object_points = np.float64(list(product((0, 40), repeat=3)))
k = np.float64([[800, 0, 320], [0, 800, 240], [0, 0, 1]])
r_true = np.array([0.12, -0.18, 0.04])
t_true = np.array([10., 20., 500.])
observed, _ = cv.projectPoints(object_points, r_true, t_true, k, None)
ok, r, t = cv.solvePnP(object_points, observed, k, None)
if not ok:
    raise ValueError("Không tìm được tư thế")
rotation, _ = cv.Rodrigues(r)
depths = (object_points @ rotation.T + t.ravel())[:, 2]
predicted, _ = cv.projectPoints(object_points, r, t, k, None)
errors = np.linalg.norm((observed - predicted).reshape(-1, 2), axis=1)
print("t (mm)", t.ravel().round(3))
print("mọi điểm trước camera", bool(np.all(depths > 0)))
print("RMSE (px)", round(float(np.sqrt(np.mean(errors ** 2))), 6))
```

```text
t (mm) [ 10.  20. 500.]
mọi điểm trước camera True
RMSE (px) 0.0
```

## Lỗi thường gặp

- Dùng H theo chiều bàn sang ảnh để đo. Đưa một mốc ảnh qua H và kiểm tra đơn vị đích.
- Đo điểm trên đáy và trên đỉnh hộp bằng cùng H mặt bàn. Dùng mốc đồng phẳng hoặc mô hình 3D phù hợp.
- Đảo thứ tự cặp điểm khi chạy PnP. Vẽ điểm chiếu lại có số thứ tự và kiểm tra độ sâu.

## Ứng dụng thực tế

- Đo kích thước bản in đặt phẳng trên băng tải.
- Ước lượng góc đặt của khối lắp ráp dựa vào các góc đã biết.

## Tóm tắt

- Homography đo các điểm thuộc mặt phẳng tham chiếu.
- PnP dùng điểm vật 3D và ảnh 2D để tìm tư thế.
- Đơn vị mốc quyết định đơn vị t và độ dài trên mặt phẳng.

```text
Pixel khử méo → H ảnh sang bàn → khoảng cách mm
Điểm vật 3D + ảnh 2D + K → PnP → R,t → chiếu lại
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** H ánh xạ mốc ảnh hợp lệ sang đâu trong phép đo?

- A. Mặt phẳng chuẩn
- B. Mọi độ sâu
- C. Danh sách video
- D. Vận tốc

**Câu 2.** PnP dùng bao nhiêu loại điểm tương ứng?

- A. Chỉ 3D
- B. Điểm vật 3D và ảnh 2D
- C. Hai tập màu
- D. Chỉ ảnh 2D không nhãn

**Câu 3.** Cấu hình mốc nào suy biến với H tối thiểu?

- A. Bốn góc tứ giác
- B. Bốn góc chữ nhật
- C. Bốn điểm thẳng hàng
- D. Mốc phủ bề mặt

**Câu 4.** Đơn vị t đến từ đâu?

- A. Pixel K
- B. Tên tệp
- C. Số camera
- D. Đơn vị của điểm vật

### Vận dụng

**Câu 5.** (a,b,c)=(20,30,2) cho điểm phẳng nào?

- A. (10,15)
- B. (20,30)
- C. (40,60)
- D. (10,30)

**Câu 6.** Hai mốc phẳng chênh (30,40) mm. Độ dài?

- A. 70
- B. 50
- C. 10
- D. 2500

**Câu 7.** Điểm vật nhập mm, t_z=500. Độ dài này theo mét?

- A. 500
- B. 50
- C. 0,5
- D. 0,05

**Câu 8.** H ảnh sang bàn được kiểm bằng cách nào?

- A. Xem tên biến
- B. Đo bằng cả RGB và HSV
- C. Thay nhãn lớp
- D. Chiếu mốc ảnh đã biết và so với tọa độ bàn

### Phân tích

**Câu 9.** Một cạnh nằm cao hơn mặt bàn. Dùng H mặt bàn sẽ trả gì?

- A. Giao của các tia với mặt bàn
- B. Độ cao đúng
- C. Chiều dài thật luôn đúng
- D. Pose đầy đủ

**Câu 10.** Hai nghiệm PnP có residual thấp nhưng một nghiệm đặt điểm sau camera. Chọn nghiệm nào?

- A. Nghiệm sau camera
- B. Nghiệm có điểm trước camera
- C. Nghiệm có nhiều hệ số hơn
- D. Lấy trung bình hai nghiệm

## Bài tập thực hành

### Bài 1 – Cơ bản

Dùng H ô 1 đổi hai pixel (10,5) và (30,5). Kiểm tra đoạn nằm ngang dài bao nhiêu.

```python
samples = [(10, 5), (30, 5)]
# TODO: đổi cả hai điểm rồi đo
```

### Bài 2 – Trung bình

Dùng ảnh bàn cờ giữ lại ở CV5.2. Khử méo điểm và fit H bằng bốn góc ngoài của lưới góc trong. Đo đoạn mốc ở giữa lưới. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/left01.jpg)

```python
idx = [0, 8, 53, 45]
# TODO: chạy sau CV5.2, dùng K và distortion đã fit
```

### Bài 3 – Thử thách

So H khi mốc tập trung một góc với khi mốc phủ vùng đo. Tự thiết kế nhiễu và tiêu chí đánh giá trên các đoạn giữ lại.

```python
placements = ("tập trung", "phủ vùng")
# TODO: fit hai H rồi đo trên cùng tập đoạn giữ lại
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| H dùng để đo ở đâu? | Trên mặt phẳng chuẩn. |
| Sau khi nhân H có bước gì? | Chia cho tọa độ cuối. |
| PnP trả R,t theo chiều nào? | Hệ vật sang hệ camera. |
| Điểm ở sau camera có dùng được không? | Loại khi kiểm tra nghiệm. |
| Nguồn của đơn vị t? | Đơn vị mốc 3D. |

## Đọc thêm và câu hỏi chuyển bài

Nếu không có mốc 3D biết trước mà chỉ có hai ảnh, ràng buộc nào giúp loại cặp ghép sai? [Hình học hai góc nhìn](bai_cv5.04_hinh_hoc_hai_goc_nhin.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. H đã được fit tới hệ bàn. B đòi 3D, C và D khác đầu ra.
2. **B**. Cặp 3D–2D xác định ràng buộc chiếu. A và D thiếu một phía, C không cho tọa độ.
3. **C**. Hàng duy nhất không ràng buộc biến đổi toàn mặt. A, B, D có thể phủ 2D.
4. **D**. PnP dùng cùng tỉ lệ với hệ vật. A, B, C không cung cấp thang độ dài.
5. **A**. Chia cả hai tọa độ cho 2. B quên chia, C nhân, D chia một trục.
6. **B**. Căn 900+1600 là 50. A cộng, C lấy hiệu, D quên căn.
7. **C**. 500/1000=0,5. Các lựa chọn còn lại dùng sai hệ số.
8. **D**. D xác nhận chiều và thang đo. A, B, C không đối chiếu chuẩn.
9. **A**. H đưa điểm về mặt chuẩn. B, C, D cần thêm ràng buộc.
10. **B**. Độ sâu dương là điều kiện vật lý. A vi phạm, C không giúp và D không phải nghiệm hợp lý.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Điểm bàn là (0,0) và (40,0), độ dài 40 mm.

```python
assert dist(*(warp(p, h) for p in samples)) == 40
```

#### Bài 2 – Trung bình

Dùng tọa độ lý tưởng của board, theo đơn vị ô. Đo từ cột 2 tới cột 6 của cùng hàng và so với 4 ô.

```python
_, _, corners = holdout[0]
ideal = cv.undistortPoints(corners, k, distortion, P=k)[:, 0]
h = cv.getPerspectiveTransform(ideal[idx], board[idx, :2].copy())
p, q = [warp(ideal[index], h) for index in (20, 24)]
print("độ dài theo cạnh ô", dist(p, q))
```

#### Bài 3 – Thử thách

Dùng cùng độ nhiễu pixel và nhiều lần lặp ở hai cấu hình. Xếp sai số theo khoảng cách từ đoạn đo tới vùng mốc. Mốc phủ rộng thường giảm lỗi ngoại suy, còn đoạn gần nhóm mốc có thể tương đương.
