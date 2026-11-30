# Bài CV4.6 – Ứng dụng mặt nạ vào phép đo hình dạng

> **CV4 · 2 buổi** · Buổi 1 tách vật dính nhau. Buổi 2 đo diện tích và thử sai số biên.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Tách vật chạm nhau bằng marker và watershed.
- Đo diện tích bằng số pixel và quy đổi khi có hiệu chuẩn thích hợp.
- Định lượng mức thay đổi diện tích khi dịch đường biên.

## Ôn nhanh kiến thức cần có

Ôn contour ở CV1.3, co/giãn ở CV1.4 và mask theo instance ở CV4.3.

## Mở đầu

Trên băng tải, hai vòng đệm nằm sát nhau. Mặt nạ báo một vùng liên thông. Tổng diện tích vật liệu có thể gần đúng, nhưng hệ thống kiểm tra từng chiếc sẽ nhận một vật lớn bất thường.

## Trực giác

Hãy tưởng tượng hai ngọn đồi dính chân. Mỗi đồi vẫn có một đỉnh. Đánh dấu các đỉnh rồi lan vùng xuống chân giúp tìm được đường chia, miễn là mỗi vật để lại một đỉnh đáng tin.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Connected component | Thành phần liên thông | Tập pixel liền nhau theo quy tắc kề. | Hai vòng chạm mép thành một vùng. |
| Distance transform | Biến đổi khoảng cách | Gán mỗi pixel vật khoảng cách tới pixel nền gần nhất. | Tâm đĩa có giá trị lớn hơn mép. |
| Marker-based watershed | Phân thủy theo mốc | Lan nhãn từ mốc trên địa hình ảnh để tách vùng. | Một mốc trong mỗi vật. |
| Pixel area | Diện tích theo pixel | Số pixel thuộc mặt nạ. | 16 pixel vật trong ô vuông 4 × 4. |
| Boundary sensitivity | Độ nhạy theo biên | Mức đổi của phép đo khi dịch biên mặt nạ. | Giãn một pixel làm vật nhỏ tăng mạnh theo phần trăm. |

### Tách vật trước khi đo riêng

Một quy trình là tạo mask nhị phân, biến đổi khoảng cách, lấy vùng lõi làm mốc, rồi chạy watershed. Lõi có thể lấy bằng ngưỡng theo khoảng cách hoặc cực đại cục bộ. Ngưỡng toàn cục có thể loại mốc của vật nhỏ. Nên xem bản đồ mốc trước khi đo. Trong ví dụ OpenCV, mốc 1 là nền chắc chắn, mốc từ 2 trở lên là vật và 0 là vùng chưa biết. OpenCV trả −1 ở biên. Để báo diện tích từng vật, dùng phần mốc đã lan nằm trong mask vật. Ghi số pixel vật chưa được gán ID để biết diện tích bị loại ở đường chia. [OpenCV Watershed](https://docs.opencv.org/4.x/d3/db4/tutorial_py_watershed.html)

### Từ pixel đến diện tích và sai số

Nếu kích thước mỗi pixel tại mặt phẳng đo là sₓ và sᵧ, diện tích A = n × sₓ × sᵧ. n là số pixel thuộc vật. sₓ, sᵧ tính bằng mm/pixel theo hai trục. Ví dụ n = 16, sₓ = 0,2 và sᵧ = 0,5 thì mỗi pixel phủ 0,1 mm² và A = 1,6 mm². Quy đổi hằng số phù hợp khi tỉ lệ gần như đồng nhất trong mặt phẳng đã hiệu chỉnh. Nếu vật xa gần khác nhau trong ảnh phối cảnh, cần hiệu chuẩn hình học hoặc giữ đơn vị pixel.

Với diện tích chuẩn 16 và dự đoán 20, sai số tuyệt đối là |20 − 16| = 4 pixel, sai số tương đối là 4/16 = 25%. Khi chuẩn bằng 0, tỷ lệ tương đối không xác định. Báo sai số tuyệt đối và số ca chuẩn rỗng.

Một hình vuông 4 × 4 không chạm mép ảnh có 16 pixel. Co một pixel với lân cận vuông 3 × 3 còn 2 × 2 = 4, giãn được 6 × 6 = 36. Khoảng này là phép thử độ nhạy dưới giả định biên sai một pixel. Nó cho biết độ ổn định của phép đo, còn khoảng tin cậy thống kê cần một thiết kế lấy mẫu riêng.

## Thực hành Colab

### Ô 1 – Thử độ nhạy biên

Dùng Pillow. Mặt nạ tự tạo 10 × 10, hình vuông 4 × 4 nằm giữa.

```python
from PIL import Image, ImageDraw, ImageFilter

square = Image.new("L", (10, 10))
ImageDraw.Draw(square).rectangle((3, 3, 6, 6), fill=255)
eroded = square.filter(ImageFilter.MinFilter(3))
dilated = square.filter(ImageFilter.MaxFilter(3))
for name, mask in zip(("co", "gốc", "giãn"), (eroded, square, dilated)):
    area = mask.histogram()[255]
    print(name, area, f"{area * 0.2 * 0.5:.1f} mm²")
```

```text
co 4 0.4 mm²
gốc 16 1.6 mm²
giãn 36 3.6 mm²
```

### Ô 2 – Tạo hai vật dính nhau

Dùng NumPy và OpenCV của Colab. Hai đĩa tự tạo chồng một phần. Không dùng ngẫu nhiên.

```python
import cv2 as cv
import numpy as np

mask = np.zeros((80, 100), dtype=np.uint8)
for center in ((32, 40), (66, 40)):
    cv.circle(mask, center, 19, 255, thickness=-1)
dist = cv.distanceTransform(mask, cv.DIST_L2, 5)
core = (dist > 0.7 * dist.max()).astype(np.uint8)
print("vùng vật", cv.connectedComponents(mask)[0] - 1)
print("mốc vật", cv.connectedComponents(core)[0] - 1)
```

```text
vùng vật 1
mốc vật 2
```

### Ô 3 – Lan mốc và đo

Chạy sau ô 2. Dùng khoảng cách đảo làm địa hình xám. Báo diện tích mỗi vật, số pixel chưa phân và kiểm tra tổng. Diện tích từng vùng có thể khác theo cách hiện thực watershed tại biên.

```python
count, seeds = cv.connectedComponents(core)
markers = seeds + 1
markers[(mask > 0) & (core == 0)] = 0
height = 255 - np.rint(255 * dist / dist.max()).astype(np.uint8)
terrain = cv.cvtColor(height, cv.COLOR_GRAY2BGR)
labels = cv.watershed(terrain, markers)

areas = [int(np.count_nonzero((labels == i) & (mask > 0)))
         for i in range(2, count + 1)]
total = int(np.count_nonzero(mask))
unassigned = total - sum(areas)
print("số vùng có diện tích dương", sum(area > 0 for area in areas))
print("từng vùng", areas, "chưa gán", unassigned)
assert unassigned >= 0
```

```text
số vùng có diện tích dương 2
từng vùng [<pixel vật 1>, <pixel vật 2>] chưa gán <pixel>
```

## Lỗi thường gặp

- Xem mỗi vùng liên thông là một vật khi chúng chạm nhau. Kiểm tra lõi và số mốc.
- Đổi pixel thành mm² với một tỉ lệ cho mọi vùng dù ảnh bị phối cảnh. Dùng tỉ lệ theo mặt phẳng đã hiệu chỉnh.
- Gán toàn bộ pixel biên cho một vật mà bỏ qua quy ước. Báo diện tích chưa gán và giữ cùng quy tắc khi so.

## Ứng dụng thực tế

- Đo kích thước từng linh kiện trên băng tải.
- Định lượng vùng lá bị hư hại trong ảnh chụp chuẩn hóa.

## Tóm tắt

- Tách mask thành vùng trước khi đo từng vật.
- Đếm pixel trực tiếp để đo diện tích mask.
- Thử co, giãn biên và ghi phần diện tích chưa gán.

```text
Mask → biến đổi khoảng cách → mốc → watershed → diện tích
  └→ co và giãn → độ nhạy biên
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Biến đổi khoảng cách trả gì trong mask?

- A. Độ sáng
- B. Khoảng cách tới nền gần nhất
- C. Tên lớp
- D. Diện tích vật

**Câu 2.** Cần bao nhiêu mốc vật lý tưởng cho mỗi vật?

- A. 0
- B. 2 luôn
- C. 1
- D. Bằng số pixel

**Câu 3.** OpenCV dùng mã nào cho biên watershed?

- A. −1
- B. 0
- C. 1
- D. 255

**Câu 4.** Công thức diện tích mask ở đơn vị pixel?

- A. Chiều rộng hộp
- B. Chu vi
- C. Tổng giá trị 255
- D. Số pixel vật

### Vận dụng

**Câu 5.** 16 pixel, tỉ lệ 0,2 × 0,5 mm mỗi pixel. Diện tích?

- A. 0,16 mm²
- B. 1,6 mm²
- C. 8 mm²
- D. 16 mm²

**Câu 6.** Chuẩn 16, dự đoán 20. Sai số tương đối?

- A. 4%
- B. 20%
- C. 25%
- D. 125%

**Câu 7.** Co hình vuông 4 × 4 một pixel bằng kernel vuông 3 × 3, hình còn bao nhiêu pixel?

- A. 4
- B. 8
- C. 12
- D. 16

**Câu 8.** Chuẩn rỗng, dự đoán 5 pixel. Nên báo gì?

- A. Sai số tương đối 0
- B. Sai số tương đối 5%
- C. Sai số tương đối 100%
- D. Sai số tuyệt đối 5 pixel

### Phân tích

**Câu 9.** Distance threshold toàn cục làm vật nhỏ mất mốc. Đọc gì trước?

- A. Bản đồ mốc
- B. Ngày tạo file
- C. Seed split
- D. Kiểu chữ nhãn

**Câu 10.** Tổng diện tích hai vật nhỏ hơn diện tích mask gốc. Kiểm tra gì?

- A. Mã ảnh
- B. Thứ tự import
- C. Pixel biên và vùng chưa gán
- D. Tốc độ CPU

## Bài tập thực hành

### Bài 1 – Cơ bản

Đổi hình vuông thành 6 × 6. In diện tích khi co và giãn.

```python
square = Image.new("L", (12, 12))
# TODO: vẽ hình vuông 6 × 6 rồi đo sau co và giãn
```

### Bài 2 – Trung bình

Dùng ảnh đồng xu thật của scikit-image. Đổi ngưỡng lấy lõi và vẽ mốc để tìm một ca vật mất mốc hoặc tách thừa. Đây là kiểm tra trực quan vì ảnh mẫu không có mask chuẩn. [scikit-image coins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coins)

```python
from skimage.data import coins

image = coins()
# TODO: ngưỡng ảnh và vẽ các lõi từ biến đổi khoảng cách
```

### Bài 3 – Thử thách

Tạo hai cặp vật nhỏ và lớn, rồi đánh giá độ nhạy biên cùng một pixel. Tiêu chí là báo số vùng, phần trăm thay đổi và dẫn ra trường hợp phép đo không ổn định.

```python
for side in (4, 20):
    # TODO: tạo các mask có khoảng trống ở biên và so biến thiên
    pass
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Watershed cần gì? | Marker cho nền và từng vật. |
| Diện tích mask theo pixel? | Đếm pixel thuộc mask. |
| Khi nào đổi được mm²? | Khi biết diện tích pixel tại mặt phẳng đo. |
| Sai số tương đối khi chuẩn rỗng? | Không xác định. |
| Tại sao co và giãn? | Đo độ nhạy với dịch biên. |

## Đọc thêm và câu hỏi chuyển bài

Hai phương pháp có IoU gần nhau nhưng dự đoán diện tích chênh lệch. Chọn phương pháp vận hành bằng cách nào? Tiếp tục ở [CV4.7](bai_cv4.07_project_phan_doan_do_vung_vat_the.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **B**. B đo khoảng cách. Độ sáng có thể là đầu vào thô, tên và diện tích là đại lượng khác.
2. **C**. Một mốc giúp một vùng lan. Không mốc dễ nhập vùng, nhiều mốc dễ tách thừa.
3. **A**. −1 là biên. 0 đánh dấu chưa biết ở đầu vào, 1 là nền ví dụ, 255 là cường độ mask.
4. **D**. Đếm pixel thuộc vật. A, B không phải diện tích, C gấp 255 lần nếu mask mã hóa như ví dụ.
5. **B**. Mỗi pixel phủ 0,1 mm². A sai dấu thập phân, C dùng một chiều, D chưa quy đổi.
6. **C**. Lấy 4 chia 16. A là độ chênh pixel, B chia cho dự đoán, D là tỷ lệ dự đoán trên chuẩn.
7. **A**. Mỗi cạnh giảm 2, còn 2 × 2. Các kết quả khác giữ lại quá nhiều viền.
8. **D**. Mẫu số bằng 0 nên ba tỷ lệ không xác định. Chênh lệch tuyệt đối là 5.
9. **A**. Bản đồ mốc cho thấy vật nào thiếu lõi. Ba dữ kiện còn lại không kiểm tra mốc.
10. **C**. Các pixel chưa nhận ID giải thích chênh lệch. Các lựa chọn khác không làm hạch toán diện tích.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Kết quả là 16, 36, 64 pixel.

```python
square = Image.new("L", (12, 12))
ImageDraw.Draw(square).rectangle((3, 3, 8, 8), fill=255)
print([m.histogram()[255] for m in (
    square.filter(ImageFilter.MinFilter(3)), square,
    square.filter(ImageFilter.MaxFilter(3)))])
```

#### Bài 2 – Trung bình

Bắt đầu bằng Otsu, so ba tỷ lệ lấy lõi trên cùng mask. Đọc số thành phần cùng vị trí trên ảnh.

```python
from skimage.data import coins
import matplotlib.pyplot as plt

image = coins()
_, foreground = cv.threshold(image, 0, 255, cv.THRESH_OTSU | cv.THRESH_BINARY)
dist = cv.distanceTransform(foreground, cv.DIST_L2, 5)
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, threshold in zip(axes, (0.4, 0.6, 0.8)):
    core = (dist > threshold * dist.max()).astype(np.uint8)
    count, components = cv.connectedComponents(core)
    ax.imshow(image, cmap="gray")
    ax.imshow(np.ma.masked_equal(components, 0), cmap="tab20", alpha=0.6)
    ax.set_title(f"{threshold:.1f}, mốc={count - 1}")
plt.show()
```

#### Bài 3 – Thử thách

Gộp các cột diện tích sau co, gốc, sau giãn và độ lệch tương đối. Hình 4 × 4 có độ tăng khi giãn là 125%. Hình 20 × 20 tăng (484 − 400)/400 = 21% cùng độ dịch biên.
