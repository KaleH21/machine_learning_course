# Bài CV1.5 – Biến đổi ảnh: co giãn, xoay và phối cảnh

> **CV1 · 1 buổi** · Đưa ảnh và mặt nạ về cùng kích thước, hướng và góc nhìn.

## Sau bài này bạn có thể

- Chọn kích thước và phép nội suy phù hợp khi thu, phóng ảnh hoặc đổi kích thước mặt nạ nhãn.
- Đọc ma trận affine và xoay ảnh quanh tâm với khung kết quả đủ rộng.
- Chỉnh phối cảnh bằng bốn cặp góc tương ứng và đo sai số chiếu lại.
- Áp dụng cùng biến đổi hình học lên ảnh và mặt nạ để giữ chúng thẳng hàng.

## Ôn nhanh

1 buổi. Dự đoán tọa độ và kích thước trước khi chạy, sau đó kiểm tra nhãn trên ảnh đã chỉnh.

CV1.1 phân biệt `(x, y)` với `[y, x]`. Bài 1.8 đã nhân ma trận với vector. CV1.3 dùng hộp bao để cắt vùng ảnh.

## Tình huống thực tế

Một thẻ trên bàn có ảnh chụp dạng hình thang. Người đọc muốn thấy mặt thẻ thẳng và giữ lại toàn bộ chữ. Kéo rộng ảnh hoặc xoay có thể làm hình dễ nhìn hơn, nhưng vẫn còn hai cạnh bên nghiêng. Ta cần bước nào để đưa bốn góc về đúng chỗ?

## Trực giác

Hãy coi ảnh là giấy kẻ ô. Thu hoặc phóng thay số ô. Xoay đổi hướng cả tờ quanh một chốt. Chỉnh phối cảnh kéo bốn góc theo những hướng khác nhau. Lưới đích hiếm khi trùng hoàn toàn với lưới cũ nên mỗi ô mới cần một quy tắc lấy giá trị.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Aspect ratio | Tỉ lệ khung hình | 240 ÷ 160 = 1,5. Đổi về 120 × 80 giữ tỉ lệ này. |
| Interpolation | Nội suy | Ước lượng giá trị tại vị trí giữa hai pixel nguồn. |
| Affine transform | Biến đổi affine | Xoay, tịnh tiến hoặc co giãn với các đường song song vẫn song song. |
| Homography | Phép chiếu phẳng | Đưa ảnh mặt thẻ phẳng từ tứ giác về hình chữ nhật. |
| Reprojection error | Sai số chiếu lại | Khoảng cách giữa góc sau biến đổi và đích mong đợi. |

### Kích thước và nội suy

`dsize` viết chiều rộng trước chiều cao. Thu ảnh 240 × 160 về 120 × 80 có `sx=120/240=0,5` và `sy=80/160=0,5`. `sx, sy` là hệ số không đơn vị. Nếu một hệ số lớn hơn hệ số kia, hình bị kéo méo. Khi cần kích thước đích cố định mà vẫn giữ tỉ lệ, có thể co đều rồi thêm viền.

Với điểm nguồn cách mẫu trái một phần tư pixel, nội suy tuyến tính một chiều giữa giá trị 20 và 100 cho `0,75 × 20 + 0,25 × 100 = 40`. Hai trọng số cộng bằng 1. Nội suy song tuyến (bilinear interpolation) làm tương tự theo cả hai trục. Gần nhất (nearest neighbor) lấy giá trị từ một mẫu. Thu nhỏ ảnh thông thường có thể thử `INTER_AREA` để gộp thông tin vùng. Khi đổi kích thước mặt nạ nhãn, dùng `INTER_NEAREST` để giữ nhãn. Giữa nhãn 0 và 2, nội suy tuyến tính có thể cho 1 dù nhãn 1 chưa từng xuất hiện.

### Affine và khung ảnh đích

Với ma trận affine 2 × 3, tọa độ mới là `x′=a·x+b·y+tx` và `y′=c·x+d·y+ty`. `x,y,x′,y′` và độ tịnh tiến `tx,ty` tính bằng pixel. `a,b,c,d` là các hệ số tuyến tính không đơn vị. Ví dụ ma trận có hàng `[1,0,12]` và `[0,1,−5]` đưa `(30,20)` tới `(42,15)`. Với `getRotationMatrix2D`, góc dương đo bằng độ theo chiều ngược kim đồng hồ trên ảnh. Tâm xoay theo thứ tự `(x,y)`.

`warpAffine` và `warpPerspective` thông thường nhận ma trận từ nguồn sang đích. Khi điền từng pixel đích, OpenCV tra ngược về nguồn và nội suy. Nếu tọa độ nguồn nằm ngoài ảnh, giá trị đệm mặc định là 0. Nếu vùng ảnh đã xoay vượt khung đích, vùng đó bị cắt. Ta có thể chiếu bốn góc, lấy hộp bao, dịch hộp về gốc rồi tăng kích thước ảnh đích.

### Chỉnh phối cảnh trên một mặt phẳng

Ma trận 3 × 3 đưa `[x,y,1]` thành `[u,v,s]`, rồi ra pixel đích `(u/s, v/s)` khi `s≠0`. `s` là hệ số chuẩn hóa trong tọa độ đồng nhất (homogeneous coordinates), `u,v` là giá trị trung gian, `x,y` là tọa độ nguồn theo pixel. Ví dụ `[u,v,s]=[8,6,2]` cho điểm `(4,3)` pixel. Bước chia cho `s` cho phép hai cạnh hội tụ sau phép chiếu dù song song trên mặt thẻ.

Cần bốn cặp điểm tương ứng. Chọn bốn góc phân biệt tạo tứ giác lồi, không có ba điểm thẳng hàng. Dùng cùng thứ tự nguồn và đích, chẳng hạn trên trái → trên phải → dưới phải → dưới trái. Chiều rộng và chiều cao của ảnh đích nên dựa trên tỉ lệ mặt thẻ thật nếu cần đo. Một phép chiếu phẳng xử lý đúng một mặt phẳng. Với tài liệu uốn cong, các vùng vẫn có thể méo. Sai số chiếu lại trên bốn góc đã dùng chỉ kiểm tra phép ánh xạ các điểm đã chọn, cần nhìn kết quả để phát hiện chọn nhầm góc.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các hình được tạo từ dữ liệu của bài.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "opencv-python-headless<5" matplotlib scikit-image
```

### Ô 1 – Nạp thư viện và tạo thẻ

Ô đầu tiên. Dữ liệu tự tạo gồm một mặt thẻ xám và mặt nạ nhãn 0, 2 trên cùng lưới.

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

card = np.full((100, 180), 220, np.uint8)
cv.rectangle(card, (6, 6), (173, 93), 80, 2)
cv.putText(card, "CV1", (24, 57), cv.FONT_HERSHEY_SIMPLEX, 1.5, 30, 2)
labels = np.zeros_like(card)
labels[15:82, 16:56] = 2
print("Thẻ và mặt nạ:", card.shape, labels.shape)
```

```text
Thẻ và mặt nạ: (100, 180) (100, 180)
```

### Ô 2 – Thu nhỏ và giữ nhãn

Sau Ô 1. Cả hai đầu ra cao 50, rộng 90. So nhãn bằng np.unique.

```python
small = cv.resize(card, (90, 50), interpolation=cv.INTER_AREA)
small_labels = cv.resize(labels, (90, 50), interpolation=cv.INTER_NEAREST)
print("Shape:", small.shape)
print("Nhãn:", np.unique(small_labels))
```

```text
Shape: (50, 90)
Nhãn: [0 2]
```

### Ô 3 – Xoay và mở rộng khung

Sau Ô 1. So cùng phép xoay 28 độ trong khung cũ và khung vừa đủ chứa các tâm pixel góc.

```python
h, w = card.shape
center = ((w-1) / 2, (h-1) / 2)
turn = cv.getRotationMatrix2D(center, 28, 1.0)
corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
rotated_points = cv.transform(corners[None], turn)[0]
# Làm tròn ra ngoài để hộp đích chứa các góc đã biến đổi.
low = np.floor(rotated_points.min(axis=0)).astype(int)
high = np.ceil(rotated_points.max(axis=0)).astype(int)
wide_turn = turn.copy()
# Đưa góc trên trái của hộp bao đổi về gốc ảnh đích.
wide_turn[:, 2] -= low
out_w, out_h = (high-low+1).tolist()
cropped = cv.warpAffine(card, turn, (w, h))
expanded = cv.warpAffine(card, wide_turn, (out_w, out_h))
print("Khung cũ và khung mở rộng:", cropped.shape, expanded.shape)
```

```text
Khung cũ và khung mở rộng: (100, 180) (174, 206)
```

### Ô 4 – Chỉnh phối cảnh ảnh và mặt nạ

Sau Ô 3. Mô phỏng tứ giác chụp nghiêng bằng một phép chiếu đã biết rồi đưa về thẻ chuẩn. Đầu ra có sai số góc xấp xỉ 0 pixel.

```python
skewed_corners = np.float32([[26, 14], [185, 30], [165, 138], [14, 116]])
skew = cv.getPerspectiveTransform(corners, skewed_corners)
photo = cv.warpPerspective(card, skew, (210, 160))
skewed_labels = cv.warpPerspective(
    labels, skew, (210, 160), flags=cv.INTER_NEAREST
)
correct = cv.getPerspectiveTransform(skewed_corners, corners)
flat = cv.warpPerspective(photo, correct, (w, h))
flat_labels = cv.warpPerspective(
    skewed_labels, correct, (w, h), flags=cv.INTER_NEAREST
)
mapping = cv.perspectiveTransform(skewed_corners[None], correct)[0]
error = np.linalg.norm(mapping-corners, axis=1)
print("Sai số góc lớn nhất (pixel):", round(float(error.max()), 3))
print("Shape, nhãn:", flat.shape, np.unique(flat_labels))
```

```text
Sai số góc lớn nhất (pixel): 0.0
Shape, nhãn: (100, 180) [0 2]
```

### Ô 5 – Đối chiếu phần viền và hình dạng thẻ

Sau Ô 4. Trong hình, khung mở rộng giữ trọn viền. Thẻ chỉnh thẳng có thể hơi mờ hơn vì ảnh đã được nội suy hai lần.

```python
fig, axes = plt.subplots(2, 3, figsize=(10, 6))
images = [card, cropped, expanded, photo, flat, flat_labels]
titles = ["Gốc", "Xoay khung cũ", "Xoay mở rộng", "Chụp nghiêng",
          "Chỉnh phẳng", "Nhãn sau chỉnh"]
for ax, image, title in zip(axes.flat, images, titles):
    vmax = 2 if title == "Nhãn sau chỉnh" else 255
    ax.imshow(image, cmap="gray", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

### Ô 6 – Kiểm tra nhãn sau hai lần chiếu

Sau Ô 5. So mặt nạ gốc và mặt nạ đã chỉnh phối cảnh về khung ban đầu. **Intersection over Union (IoU, giao trên hợp)** lấy số pixel cùng thuộc vật chia cho số pixel thuộc vật trong ít nhất một mặt nạ. Nếu giao có 8 pixel và hợp có 10 pixel thì IoU bằng 0,8.

```python
before = labels == 2
after = flat_labels == 2
overlap = np.count_nonzero(before & after)
union = np.count_nonzero(before | after)
print("Mã nhãn:", np.unique(flat_labels).tolist())
print(f"IoU nhãn 2: {overlap / union:.3f}")
```

```text
Mã nhãn: [0, 2]
IoU nhãn 2: 0.992
```

**Tự kiểm tra.** Xác nhận tập mã vẫn là `[0, 2]`. Giải thích vì sao chiếu bốn góc chính xác vẫn có thể cho IoU dưới 1 do hai lần lấy mẫu trên lưới pixel.

## Phân tích kết quả và lỗi

Xoay 28 độ trong khung cũ giữ shape (100, 180) nhưng cắt viền. Khung mở rộng tăng lên (174, 206), đủ chứa cả bốn góc đã chiếu. Sau chỉnh phối cảnh, thẻ trở lại shape cũ và mặt nạ vẫn chỉ có nhãn 0, 2. Để kiểm tra thẳng hàng, có thể chồng biên mặt nạ lên ảnh đã chỉnh hoặc đọc các pixel tại cùng tọa độ.

| Dấu hiệu | Kiểm tra và cách sửa |
|---|---|
| Shape bị đảo | Xem thứ tự dsize. In shape để đối chiếu với chiều cao và rộng cần có. |
| Mặt nạ xuất hiện nhãn lạ | In np.unique sau phép biến đổi. Dùng nội suy gần nhất. |
| Xoay làm mất góc | Chiếu bốn góc và mở rộng đích. Dùng cùng độ dịch cho ảnh và mặt nạ. |
| Chữ lộn đầu hoặc trái phải | Xem thứ tự bốn điểm nguồn và đích. Đánh dấu thứ tự lên ảnh trước khi chỉnh. |
| Kết quả nhìn gọn nhưng đo sai | Xem lại tỉ lệ đích và giả định vật phẳng. Hiệu chuẩn với vật có kích thước đã biết. |

## Ứng dụng thực tế

- Quét hóa đơn đưa mặt giấy về tỉ lệ hợp lý trước khi nhận dạng chữ.
- Kiểm tra kích thước linh kiện dùng mẫu phẳng để chuẩn hóa ảnh chụp.
- Dữ liệu huấn luyện biến đổi ảnh và nhãn cùng ma trận để nhãn khớp pixel.

## Tóm tắt

1. Tính theo chiều rộng và cao riêng khi đổi kích thước.
2. Chọn cách nội suy theo ảnh thường hay nhãn rời rạc.
3. Affine giữ các đường song song.
4. Phép chiếu phẳng cần bốn cặp góc hợp lệ.
5. Kiểm tra tọa độ, khung đích và chất lượng hình sau biến đổi.

```text
Ảnh + nhãn → chọn resize, affine hoặc phối cảnh
           → chọn kích thước đích và nội suy
           → kiểm tra góc, hình và tập nhãn
```

## Trắc nghiệm

### Nhớ và hiểu

1. Trong cv.resize, dsize xếp theo thứ tự nào? **A.** Cao, rộng · **B.** Rộng, cao · **C.** Kênh, cao · **D.** Cao, rộng, kênh
2. Biến đổi affine giữ điều gì? **A.** Mọi độ dài · **B.** Mọi góc · **C.** Tính song song · **D.** Mọi diện tích
3. Phép biến đổi phối cảnh của OpenCV dùng ma trận cỡ nào? **A.** 2 × 2 · **B.** 2 × 3 · **C.** 3 × 2 · **D.** 3 × 3
4. Đổi mặt nạ nhãn nên thử nội suy nào? **A.** Gần nhất · **B.** Tuyến tính · **C.** Bậc ba · **D.** Trung bình vùng

### Vận dụng

5. Ảnh 240 × 160 thu về 120 × 80 có hệ số theo hai trục nào? **A.** 2 và 2 · **B.** 0,5 và 0,5 · **C.** 0,5 và 2 · **D.** 1 và 1
6. Tịnh tiến (30,20) bởi (12,−5) cho điểm nào? **A.** (18,25) · **B.** (42,25) · **C.** (42,15) · **D.** (25,32)
7. Tọa độ đồng nhất [8,6,2] tương ứng pixel nào? **A.** (8,6) · **B.** (8,3) · **C.** (2,2) · **D.** (4,3)
8. Ảnh xoay mất góc dù tâm đúng. Bước sửa nào hợp lý? **A.** Đổi ảnh sang RGB · **B.** Chiếu bốn góc, mở rộng và dịch khung · **C.** Đổi kiểu uint8 · **D.** Tăng góc xoay

### Phân tích

9. Bốn điểm chiếu đúng đích nhưng chữ bị phản chiếu. Nên kiểm tra gì? **A.** Thứ tự tương ứng hai bộ góc · **B.** Mức sáng trung bình · **C.** Kiểu của ảnh xám · **D.** Số file trong thư mục
10. Một tờ giấy cong đã chỉnh bốn góc nhưng dòng giữa vẫn cong. Nguyên nhân nào phù hợp? **A.** Nội suy gần nhất làm mọi dòng cong · **B.** Giấy không phẳng nên một phép chiếu không đủ · **C.** Thiếu đúng một kênh màu · **D.** Cần đảo dsize trong mọi trường hợp

## Bài tập thực hành

### Bài 1 · Thu ảnh và so shape

Sau Ô 1. Thu cả hai trục còn một phần tư kích thước, giữ tỉ lệ và in shape.

```python
# TODO: Tính kích thước đích từ shape và dùng INTER_AREA.
```

### Bài 2 · Chỉnh trang giấy trên ảnh thật

Sau Ô 1. Dùng ảnh chữ page và mô phỏng góc chụp bằng bốn điểm tự chọn. Đưa ảnh về kích thước gốc. So khả năng đọc chữ trước và sau chỉnh. [Nguồn ảnh page](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.page)

```python
from skimage import data
page = data.page()
# TODO: Tạo bốn góc nguồn, chiếu nghiêng rồi chỉnh về trang gốc.
```

### Bài 3 · Chẩn đoán nhãn sai

Sau Ô 3. Tạo hai bản xoay từ cùng mặt nạ và cùng ma trận. Đổi phương pháp nội suy và so tập nhãn. Tiêu chí đạt gồm báo tập nhãn, đo pixel đổi nhãn giữa hai cách và chọn cách phù hợp.

```python
# TODO: Dùng cùng ma trận wide_turn với hai cờ nội suy.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| dsize của OpenCV? | (rộng, cao). |
| Nội suy giữ nhãn rời rạc? | Gần nhất. |
| Affine giữ tính gì của hai đường song song? | Chúng vẫn song song. |
| Cần bao nhiêu cặp góc cho homography trong bài? | Bốn cặp hợp lệ. |
| Vì sao mở rộng khung khi xoay? | Để hình sau xoay nằm trong ảnh đích. |

## Đọc thêm và chuẩn bị bài sau

Với video, phép biến đổi ảnh phải chạy lại cho từng frame. CV1.6 sẽ đo tốc độ và kiểm tra đầu ra. [Biến đổi hình học trong OpenCV](https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html)

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — OpenCV dùng chiều rộng trước chiều cao. A là thứ tự shape hai chiều, C và D có trục kênh thừa.
2. **C** — Affine giữ song song. A, B, D có thể thay đổi khi co giãn hoặc làm xiên.
3. **D** — Ma trận 3 × 3 nhân tọa độ đồng nhất. A thiếu tịnh tiến, B dùng cho affine, C không đúng kích thước.
4. **A** — Gần nhất lấy nhãn có sẵn. B, C và D kết hợp nhiều mẫu nên có thể tạo giá trị mới.
5. **B** — Lấy kích thước đích chia nguồn. A là tỉ lệ ngược, C đảo một trục, D giữ kích thước cũ.
6. **C** — Cộng lần lượt vào x và y. A đảo hai dấu, B sai dấu trục y, D đổi thành phần.
7. **D** — Chia cả hai thành phần đầu cho 2. A không chia, B chỉ chia y, C dùng sai số.
8. **B** — Khung cần chứa hình sau xoay. A và C đổi biểu diễn, D có thể làm cắt nhiều hơn.
9. **A** — Một ghép cặp trái–phải sai vẫn có thể khớp bốn điểm đã nhập. B, C và D không xác định thứ tự.
10. **B** — Homography giả định cùng một mặt phẳng. A, C và D không giải thích độ cong hình học ở giữa.

### Bài 1 · Thu ảnh và so shape

Ảnh kết quả cao 25, rộng 45.

```python
height, width = card.shape
quarter = cv.resize(card, (width//4, height//4), interpolation=cv.INTER_AREA)
print(quarter.shape)
```

### Bài 2 · Chỉnh trang giấy trên ảnh thật

Bốn góc trong lời giải theo cùng một thứ tự. Giữ kích thước gốc vì đó là tỉ lệ tham chiếu.

```python
from skimage import data
page = data.page()
ph, pw = page.shape
base = np.float32([[0, 0], [pw-1, 0], [pw-1, ph-1], [0, ph-1]])
quad = np.float32([[28, 18], [pw-24, 29], [pw-9, ph-2], [7, ph-15]])
warp = cv.getPerspectiveTransform(base, quad)
oblique = cv.warpPerspective(page, warp, (pw, ph))
restore = cv.getPerspectiveTransform(quad, base)
straight = cv.warpPerspective(oblique, restore, (pw, ph))
fig, axes = plt.subplots(1, 3, figsize=(11, 4))
for ax, image in zip(axes, (page, oblique, straight)):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")
plt.show()
```

### Bài 3 · Chẩn đoán nhãn sai

Mặt nạ gần nhất giữ 0 và 2. Tuyến tính có thể sinh nhãn 1 tại ranh giới.

```python
for flag in (cv.INTER_NEAREST, cv.INTER_LINEAR):
    result = cv.warpAffine(labels, wide_turn, (out_w, out_h), flags=flag)
    print("Nhãn:", np.unique(result), "pixel nhãn 1:", np.sum(result == 1))
```
