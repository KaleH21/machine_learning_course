# Bài CV1.1 – Pixel và không gian màu RGB, BGR, HSV, Grayscale

> **CV1 · 1 buổi** · Đọc ảnh, kiểm tra kênh và tách vùng theo màu.

## Sau bài này bạn có thể

- Đọc shape, kiểu dữ liệu và giá trị của một pixel trong ảnh NumPy.
- Chuyển đúng giữa BGR, RGB, ảnh xám và HSV theo yêu cầu đầu vào.
- Dùng mặt nạ để giữ vùng màu quan tâm và đo số pixel được chọn.
- Chẩn đoán ảnh sai màu hoặc ngưỡng HSV bỏ sót vật.

## Ôn nhanh

1 buổi. Dự đoán màu của một pixel trước khi hiển thị, rồi chốt cách đọc và kiểm tra mặt nạ.

Ôn chỉ mục và lát cắt mảng NumPy ở bài 1.3. Với ảnh chữ số ở bài 3.13, mỗi pixel mang một giá trị mức xám.

## Tình huống thực tế

Ảnh tem đỏ trông thành xanh dương khi hiển thị. Cùng lúc, hệ thống báo tem mất màu khi đưa ảnh về mức xám. Bạn sẽ kiểm tra các giá trị tại chính giữa tem trước khi thay thuật toán.

## Trực giác

Hãy hình dung mỗi điểm ảnh màu có ba núm điều chỉnh. Một nơi ghi thứ tự đỏ, lục, lam. Nơi khác ghi lam, lục, đỏ. HSV mô tả màu bằng vị trí trên vòng màu, mức đậm của màu và mức sáng. Nhờ đó, ta có thể giữ sắc xanh lá trong khi cho phép độ sáng thay đổi trong một khoảng.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Pixel · Channel | Điểm ảnh · kênh | Pixel tại hàng 1, cột 2 có ba kênh với ảnh RGB. |
| Color space | Không gian màu | RGB mô tả màu qua đỏ, lục, lam. HSV dùng H, S, V. |
| Grayscale | Ảnh mức xám | Mỗi pixel có một giá trị, ví dụ 76 trên ảnh 8 bit. |
| Binary mask | Mặt nạ nhị phân | 255 giữ pixel thuộc tem, 0 bỏ pixel nền. |
| ROI · Region of interest | Vùng quan tâm | Cắt riêng khu vực đặt tem trước khi lọc màu. |

### Hàng, cột và kiểu dữ liệu

Với ảnh màu `(H, W, 3)`, `H` là số hàng và `W` là số cột. Gốc ở trên trái, `x` tăng sang phải, `y` tăng xuống dưới. Truy cập `img[y, x]`, vẽ với tọa độ `(x, y)` và cắt ảnh bằng `img[y0:y1, x0:x1]`. Lát cắt loại điểm cuối. Từ `y=1` đến trước `y=3` có 2 hàng. Lát cắt NumPy thường dùng chung bộ nhớ với ảnh gốc. Thêm `.copy()` nếu cần sửa bản cắt độc lập.

Kiểu `uint8` lưu số nguyên 0–255 trên mỗi kênh. Ảnh 2 hàng × 3 cột × 3 kênh có 18 giá trị, chiếm 18 byte dữ liệu pixel trong mảng. Phép cộng NumPy trên hai mảng cùng kiểu này có thể quay vòng. Ví dụ 250 + 10 thành 4. Nếu cần tăng sáng, chuyển sang kiểu rộng hơn, cộng, chặn ở 255 rồi đổi về `uint8`.

### Chọn biểu diễn theo câu hỏi

- **RGB/BGR.** `cv.imread` mặc định cho ảnh màu BGR. Đỏ thuần là `[0, 0, 255]` ở BGR và `[255, 0, 0]` ở RGB. Matplotlib diễn giải mảng ba kênh theo RGB.
- **Ảnh mức xám.** Giá trị xám xấp xỉ `Y = 0,299R + 0,587G + 0,114B`. `R, G, B` là cường độ ba kênh trên thang 0–255. `Y` dùng cùng thang. Đỏ thuần cho `0,299 × 255 ≈ 76`. Xanh lá thuần cho khoảng 150. Mỗi bộ ba được rút về một giá trị nên nhiều màu có thể ra cùng một mức xám.
- **HSV 8 bit thông thường của OpenCV.** `H` là Hue (sắc độ), lưu từ 0–179, tương ứng xấp xỉ 0–358 độ theo bước 2 độ. `S` là Saturation (độ bão hòa), `V` là Value (giá trị sáng theo HSV), đều từ 0–255. Nếu `R=40, G=200, B=40` thì `V=200` và `S≈255 × (200−40)/200=204`. Khi `S` gần 0, sắc độ ít có ích. Đỏ nằm quanh chỗ nối vòng nên thường cần hai khoảng H.

Với khoảng xanh lá `[45, 80, 60]` đến `[80, 255, 255]`, pixel HSV `[60, 204, 200]` qua đủ ba điều kiện và nhận 255. Pixel `[60, 20, 200]` nhận 0 vì S thấp. `inRange` giữ cả hai đầu mỗi khoảng. Các khoảng này là điểm khởi đầu cho ảnh của bài, cần đo lại khi ánh sáng hoặc camera đổi.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các hình được tạo từ dữ liệu của bài.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "opencv-python-headless<5" matplotlib scikit-image
```

### Ô 1 – Nạp thư viện

Ô đầu tiên. NumPy tạo mảng, OpenCV đổi màu, Matplotlib hiển thị. Ô này không in kết quả.

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
```

### Ô 2 – Đọc tọa độ và tự đổi thứ tự kênh

Sau Ô 1. Dữ liệu là ảnh BGR 2 × 3 tự tạo. Cột đầu đỏ, giữa xanh lá, cuối xanh dương.

```python
row = [[0, 0, 255], [40, 200, 40], [255, 0, 0]]
bgr = np.array([row, row], dtype=np.uint8)
# Trục cuối chứa kênh, đảo thứ tự để tạo ảnh RGB.
rgb_manual = bgr[:, :, ::-1].copy()
rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
assert np.array_equal(rgb_manual, rgb)
print(bgr.shape, bgr.dtype, bgr.nbytes)
print("BGR và RGB tại (0, 1):", bgr[1, 0], rgb[1, 0])
```

```text
(2, 3, 3) uint8 18
BGR và RGB tại (0, 1): [  0   0 255] [255   0   0]
```

### Ô 3 – Chuyển xám và tạo mặt nạ

Sau Ô 2. Đầu ra gồm ảnh xám 2 × 3, HSV tại cột giữa và số pixel được giữ.

```python
gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
mask = cv.inRange(hsv, (45, 80, 60), (80, 255, 255))
# bitwise_and giữ nguyên màu gốc tại những vị trí được chọn.
selected = cv.bitwise_and(bgr, bgr, mask=mask)
print("Xám hàng đầu:", gray[0])
print("HSV xanh lá:", hsv[0, 1])
print("Số pixel được chọn:", cv.countNonZero(mask))
```

```text
Xám hàng đầu: [ 76 134  29]
HSV xanh lá: [ 60 204 200]
Số pixel được chọn: 2
```

### Ô 4 – Đối chiếu ảnh và mặt nạ

Sau Ô 3. Trong hình, chỉ cột giữa còn màu. Mặt nạ trắng ở đúng hai pixel được giữ.

```python
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
axes[0].imshow(rgb)
axes[0].set_title("Ảnh RGB")
axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Mặt nạ")
axes[2].imshow(cv.cvtColor(selected, cv.COLOR_BGR2RGB))
axes[2].set_title("Giữ xanh lá")
for ax in axes:
    ax.set(xlabel="Cột x (pixel)", ylabel="Hàng y (pixel)")
plt.tight_layout()
plt.show()
```

### Ô 5 – Kiểm tra vùng màu khi giảm sáng

Sau Ô 3. Dùng hai pixel màu lục trong ảnh tự tạo. Dự đoán số pixel còn lại khi giữ nguyên cả ba cận HSV. So với một phiên bản chỉ hạ cận sáng, sau đó kiểm tra cả nền trên một ảnh thật trước khi dùng ngưỡng mới.

```python
dim_bgr = (bgr.astype(np.float32) * 0.25).astype(np.uint8)
dim_hsv = cv.cvtColor(dim_bgr, cv.COLOR_BGR2HSV)
same_bounds = cv.inRange(dim_hsv, (45, 80, 60), (80, 255, 255))
lower_value = cv.inRange(dim_hsv, (45, 80, 45), (80, 255, 255))
print("HSV lục trước/sau:", hsv[0, 1].tolist(), dim_hsv[0, 1].tolist())
print("Số pixel:", [cv.countNonZero(m)
                   for m in (mask, same_bounds, lower_value)])
```

```text
HSV lục trước/sau: [60, 204, 200] [60, 204, 50]
Số pixel: [2, 0, 2]
```

**Tự kiểm tra.** Giải thích được vì sao màu vẫn có H bằng 60 nhưng mặt nạ có thể rỗng. Đọc giá trị V tại đúng vị trí trước khi thay ngưỡng H.

## Phân tích lỗi

| Dấu hiệu | Kiểm tra | Cách sửa |
|---|---|---|
| Đỏ bị hiển thị thành xanh dương | In pixel đã biết màu. | Đổi BGR sang RGB ngay trước khi vẽ. |
| Mặt nạ trắng cả vùng xám | In HSV của nền và của vật. | Nâng cận dưới S dựa trên mẫu nền. |
| Một phần biển đỏ biến mất | Đọc H của cả phần giữ và phần mất. | Ghép hai khoảng quanh H=0 và H=179 bằng OR. |
| Mở ảnh thất bại | `cv.imread(path)` trả `None`. | Kiểm tra đường dẫn và định dạng trước `cvtColor`. |
| Cắt hoặc sửa nhầm vùng | In shape, tọa độ góc và pixel mẫu. | Dùng `[y, x]` và sao chép ROI khi cần. |

## Ứng dụng thực tế

- Sản xuất dùng dấu màu để phát hiện tem đặt lệch qua vị trí mặt nạ.
- Nông nghiệp đo tỉ lệ điểm ảnh xanh trong khay cây sau khi giới hạn vùng ảnh.
- Số hóa tài liệu chuyển sang xám trước khi tách chữ, nếu màu mực không phải tiêu chí phân biệt.

## Tóm tắt

1. Shape cho biết kích thước mảng và số kênh.
2. Thứ tự BGR/RGB quyết định cách đọc mỗi bộ ba.
3. Ảnh xám gộp ba kênh thành một giá trị.
4. HSV tách sắc độ khỏi độ bão hòa và giá trị sáng.
5. Mặt nạ cần được kiểm tra bằng hình và số.

```text
Ảnh màu → đọc [y, x], dtype
        → RGB để vẽ
        → xám để phân tích cường độ
        → HSV → kiểm tra khoảng → mặt nạ → vùng màu
```

## Trắc nghiệm

### Nhớ và hiểu

1. Trong ảnh (80, 120, 3), chiều rộng là bao nhiêu? **A.** 80 · **B.** 120 · **C.** 3 · **D.** 240
2. Màu đỏ thuần trong BGR là gì? **A.** [255,0,0] · **B.** [0,255,0] · **C.** [0,0,255] · **D.** [255,255,255]
3. Thành phần nào đo độ bão hòa trong HSV? **A.** H · **B.** S · **C.** V · **D.** Y
4. Thang H với BGR2HSV trên uint8 là gì? **A.** 0–255 · **B.** 0–1 · **C.** 0–360 · **D.** 0–179

### Vận dụng

5. Muốn đọc pixel tại x=4, y=2, dùng cách nào? **A.** `img[2,4]` · **B.** `img[4,2]` · **C.** `img[4:2]` · **D.** `img[:,4]`
6. ROI `img[2:7,3:9]` của ảnh màu đủ lớn có shape nào? **A.** (6,5,3) · **B.** (5,6,3) · **C.** (7,9,3) · **D.** (5,6)
7. Với khoảng HSV trong bài, pixel [60,20,200] nhận gì? **A.** 60 · **B.** 20 · **C.** 255 · **D.** 0
8. Tăng sáng 250 thêm 10 và giới hạn 255. Thao tác nào đúng? **A.** Cộng uint8 rồi chặn · **B.** Ép về bool · **C.** Ép int16, cộng, chặn rồi ép uint8 · **D.** Đảo kênh

### Phân tích

9. Một nhãn đỏ có điểm H=1 và H=178, S và V đều đạt. Muốn giữ cả hai, làm gì? **A.** Lấy AND hai mặt nạ đỏ · **B.** Dùng hai khoảng H và OR · **C.** Đặt H từ 0–179 để lọc riêng đỏ · **D.** Giảm V của ảnh xuống 0
10. Hai vật khác màu cho cùng Y trong ảnh xám. Điều nào hợp lý? **A.** Tăng ngưỡng Y để luôn tách được · **B.** Đổi xám ngược lại RGB để lấy đủ màu · **C.** Giữ ảnh màu và thử khoảng HSV · **D.** Đảo hàng với cột

## Bài tập thực hành

### Bài 1 · Đọc một ô ảnh

Sau Ô 3. Cắt cả hai hàng và chỉ cột giữa. In shape và pixel đầu trong BGR lẫn HSV.

```python
# TODO: Lấy vùng ở cột giữa và đọc pixel trong hai biểu diễn.
```

### Bài 2 · Lọc vùng đỏ trên ảnh thật

Sau Ô 1. Dùng ảnh astronaut của scikit-image, có đầu vào RGB. Tạo hai mặt nạ đỏ và ghép lại. Hiển thị ảnh và kiểm tra một điểm nền cùng một điểm trên vùng đỏ cam. Bộ ngưỡng dưới lời giải là một ví dụ. [Nguồn ảnh astronaut](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

```python
from skimage import data
photo = data.astronaut()
# TODO: Đổi RGB sang HSV, tạo và ghép hai khoảng đỏ.
```

### Bài 3 · Tách màu khi ánh sáng đổi

Sau Ô 3. Tạo bản tối đi của ảnh, chạy lại mặt nạ cũ và đo chênh lệch số pixel được giữ. Tiêu chí đạt gồm có hai ảnh để đối chiếu, số pixel trước và sau, và một đề xuất dựa trên giá trị HSV quan sát được.

```python
# TODO: Tạo bản tối, chạy cùng ngưỡng và đối chiếu số pixel.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Shape ảnh BGR? | (H, W, 3). |
| Đọc (x, y) trong NumPy? | img[y, x]. |
| Đỏ thuần trong BGR? | [0, 0, 255]. |
| Khi nào H ít hữu ích? | Khi S gần 0. |
| Mặt nạ giữ pixel nào? | Pixel có giá trị khác 0. |

## Đọc thêm và chuẩn bị bài sau

Nếu vật sáng hơn nền nhưng chưa biết màu, có thể tách vật chỉ bằng cường độ không? CV1.2 sẽ thử điều đó. [Đổi không gian màu với OpenCV](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html)

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — 120 là số cột. A là chiều cao, C là số kênh, D không phải kích thước trục.
2. **C** — Kênh đỏ ở cuối. A là lam, B là lục, D là trắng.
3. **B** — S đo độ bão hòa. H đo sắc độ, V là giá trị sáng HSV, Y thuộc ví dụ ảnh xám.
4. **D** — OpenCV nén vòng màu về 180 mức. A áp dụng cho S và V, B và C không phải thang này.
5. **A** — NumPy truy cập theo hàng rồi cột. B đổi trục, C cắt hàng, D chọn cả cột.
6. **B** — Có 5 hàng, 6 cột và giữ 3 kênh. A hoán đổi hai trục, C dùng chỉ số cuối làm độ dài, D bỏ trục kênh.
7. **D** — S=20 thấp hơn 80. A và B là kênh đầu vào, C chỉ dùng khi đủ cả ba điều kiện.
8. **C** — Kiểu rộng giữ 260 để chặn thành 255. A đã quay vòng, B mất cường độ, D chỉ đổi thứ tự.
9. **B** — OR giữ pixel thuộc một trong hai khoảng. AND hai khoảng rời không thể giữ pixel, C giữ cả sắc khác, D phá tín hiệu.
10. **C** — HSV giữ khác biệt màu có thể dùng để tách. A cho cùng quyết định với cùng Y, B chỉ lặp mức xám, D đổi tọa độ.

### Bài 1 · Đọc một ô ảnh

Giữ dấu hai chấm để cột giữa vẫn là một trục riêng.

```python
roi = bgr[:, 1:2]
print(roi.shape, roi[0, 0], hsv[0, 1])
```

### Bài 2 · Lọc vùng đỏ trên ảnh thật

Bộ ngưỡng mẫu giữ sắc đỏ đến đỏ cam. Kiểm tra bằng hình xem các vùng nền ấm bị chọn bao nhiêu. Điểm (70, 305) được giữ, còn điểm (490, 305) nằm trên nền tối và bị loại.

```python
from skimage import data
photo = data.astronaut()
photo_hsv = cv.cvtColor(photo, cv.COLOR_RGB2HSV)
lower_red = cv.inRange(photo_hsv, (0, 90, 70), (12, 255, 255))
upper_red = cv.inRange(photo_hsv, (170, 90, 70), (179, 255, 255))
red = cv.bitwise_or(lower_red, upper_red)
# Tìm một điểm được giữ gần vùng áo và một điểm trên nền tối.
for y, x in [(305, 70), (305, 490)]:
    print((x, y), photo_hsv[y, x], red[y, x])
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(photo)
axes[0].set_title("Ảnh RGB")
axes[1].imshow(red, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Mặt nạ đỏ")
for ax in axes:
    ax.axis("off")
plt.show()
```

### Bài 3 · Tách màu khi ánh sáng đổi

Giảm ảnh còn 25% cường độ. Ở cột giữa, V giảm từ 200 xuống 50 nên thấp hơn 60. Với riêng ảnh tự tạo, có thể giảm cận V rồi kiểm tra lại cả ba cột.

```python
dim = (bgr.astype(np.float32) * 0.25).astype(np.uint8)
dim_hsv = cv.cvtColor(dim, cv.COLOR_BGR2HSV)
before = cv.inRange(dim_hsv, (45, 80, 60), (80, 255, 255))
after = cv.inRange(dim_hsv, (45, 80, 45), (80, 255, 255))
print(dim_hsv[0, 1], cv.countNonZero(before), cv.countNonZero(after))
```
