# Bài CV1.10 – Điểm đặc trưng và bộ mô tả

## Sau bài này bạn có thể

- Phân biệt việc tìm vị trí đáng chú ý và việc mô tả vùng quanh vị trí đó.
- Giải thích vì sao vùng phẳng, cạnh và góc cho đáp ứng khác nhau khi dịch một cửa sổ nhỏ.
- So Harris, SIFT và ORB khi đổi góc, độ sáng hoặc tỉ lệ ảnh.
- Chọn đúng khoảng cách cho bộ mô tả số thực và bộ mô tả nhị phân.

## Ôn nhanh

Ôn gradient ở CV1.3, phép affine ở CV1.5 và thay đổi độ sáng ở CV1.8. Buổi 1 tập trung vào phát hiện điểm. Buổi 2 so độ lặp vị trí và đọc bộ mô tả.

## Tình huống thực tế

Ảnh một món đồ trong danh mục được chụp thẳng. Khách gửi ảnh chụp nghiêng và tối hơn. Nếu lấy một pixel cũ đem so với pixel cùng tọa độ mới, hai pixel có thể thuộc hai vùng hoàn toàn khác nhau. Hãy tìm những mốc có thể xuất hiện lại rồi mô tả vùng quanh mỗi mốc.

## Trực giác

Đặt khung nhỏ lên tờ giấy trắng, đường kẻ dài và giao điểm hai đường. Kéo nhẹ khung trên giấy trắng thì gần như không đổi. Trên đường kẻ, kéo dọc theo đường thì ít đổi nhưng kéo ngang qua đường thì đổi mạnh. Tại giao điểm, kéo theo nhiều hướng đều đổi. Giao điểm thường cho vị trí dễ tìm lại hơn.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa và ví dụ |
|---|---|
| Keypoint (điểm đặc trưng) | Mốc ảnh có vị trí và đôi khi có kích thước, góc. Ví dụ góc của logo trên nhãn. |
| Detector (bộ phát hiện điểm) | Chọn vị trí nổi bật. Harris dùng biến thiên cường độ quanh điểm để tìm góc. |
| Descriptor (bộ mô tả) | Dãy số hoặc bit tóm tắt vùng quanh mốc. Hai mốc giống nhau có thể cho hai dãy gần nhau. |
| Repeatability (độ lặp vị trí) | Mức độ tìm lại mốc sau khi ảnh thay đổi. Bài này dùng tỉ lệ điểm nhìn thấy có một phát hiện gần vị trí chiếu sang. |
| Scale space (không gian tỉ lệ) | Các phiên bản ảnh ở nhiều mức làm mượt hoặc kích thước. Khi logo nhỏ đi, mức thích hợp có thể đổi. |

### Harris đo biến thiên theo hai hướng

Trong một cửa sổ, `M` là ma trận 2 × 2 có đường chéo chứa tổng có trọng số của `Ix²` và `Iy²`. Hai phần tử ngoài đường chéo chứa tổng có trọng số của `Ix*Iy`. `Ix` và `Iy` là gradient theo cột và hàng, có đơn vị mức xám/pixel nếu dùng đạo hàm theo khoảng cách một pixel. Trọng số cho biết đóng góp tương đối của từng điểm trong cửa sổ.

Harris dùng `R = det(M) - k * trace(M)**2`. `det` là định thức, `trace` là tổng đường chéo và `k` là hằng số không đơn vị, chọn 0,04 trong ví dụ. Hai vế đều có đơn vị gradient mũ bốn. Với `M = [[9, 0], [0, 9]]`, `R = 81 - 0,04*18² = 68,04`. Với `M = [[9, 0], [0, 0]]`, `R = 0 - 0,04*9² = -3,24`. Trường hợp đầu biến thiên mạnh theo cả hai hướng, trường hợp sau giống một cạnh thẳng. Khi chọn điểm, ta còn loại các điểm quá gần để tránh lấy nhiều lần quanh cùng một góc.

### SIFT và ORB còn mô tả vùng quanh điểm

| Phương pháp | Phát hiện và thông tin lưu |
|---|---|
| Harris (bộ dò góc Harris) | Cho vị trí góc và đáp ứng. Có thể ghép với một bộ mô tả riêng. Phiên bản cửa sổ cố định dễ thay đổi khi tỉ lệ đổi mạnh. |
| SIFT (biến đổi đặc trưng bất biến tỉ lệ) | Tìm điểm ở nhiều tỉ lệ, gán hướng và mô tả bằng histogram hướng gradient. Bản OpenCV mặc định trả 128 số thực cho mỗi điểm. |
| ORB (FAST có hướng và BRIEF xoay) | Tìm điểm trên các mức ảnh, gán hướng và lưu các so sánh sáng tối thành bit. Bản mặc định trả 32 byte, chứa 256 bit mỗi điểm. |

Với **Euclidean distance (khoảng cách Euclid)**, hai vector `[1, 2]` và `[4, 6]` cách nhau `sqrt(3² + 4²) = 5` theo đơn vị của vector. Với **Hamming distance (khoảng cách Hamming)**, `1010` và `1110` cách nhau 1 bit. Áp dụng Euclid cho SIFT và Hamming cho ORB mặc định. Không thể so trực tiếp độ lớn của hai khoảng cách vì chúng thuộc hai biểu diễn khác nhau.

```text
Ảnh → bộ phát hiện → vị trí, tỉ lệ, hướng
                          ↓
                  vùng quanh điểm → bộ mô tả
```

## Thực hành trên Colab

### Ô chuẩn bị – Cài thư viện nếu thiếu

Nếu notebook mới báo thiếu thư viện, chạy ô cài đặt riêng rồi chạy lại từ Ô 1. Bỏ qua nếu các thư viện đã có sẵn.

```python
%pip install "opencv-python-headless<5" matplotlib scikit-image
```

### Ô 1 – Tạo bốn biến thể có phép chiếu đã biết

Chạy trong notebook mới. Ảnh xám 512 × 512 từ scikit-image. Các biến thể chỉ thay đổi một điều kiện mỗi lần. [Nguồn ảnh camera](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera)

```python
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from skimage import data

base = data.camera()
h, w = base.shape
center = ((w - 1) / 2, (h - 1) / 2)
identity = np.eye(2, 3, dtype=np.float32)
rotation = cv.getRotationMatrix2D(center, 30, 1.0)
scale = cv.getRotationMatrix2D(center, 0, 0.70)
views = {
    "Gốc": (base, identity),
    "Xoay": (cv.warpAffine(base, rotation, (w, h)), rotation),
    "Tối": ((base.astype(float) * 0.55).astype(np.uint8), identity),
    "Thu": (cv.warpAffine(base, scale, (w, h)), scale),
}
print(base.shape, list(views))
```

```text
(512, 512) ['Gốc', 'Xoay', 'Tối', 'Thu']
```

### Ô 2 – Phát hiện điểm và đọc shape bộ mô tả

Chạy sau Ô 1. Mỗi phương pháp dùng ngân sách tối đa khoảng 400 điểm để so. SIFT có thể giữ thêm vài điểm khi đáp ứng tại ngưỡng bằng nhau.

```python
sift = cv.SIFT_create(nfeatures=400)
orb = cv.ORB_create(nfeatures=400)

def extract(image):
    corners = cv.goodFeaturesToTrack(
        image, 400, 0.01, 6, blockSize=3, useHarrisDetector=True
    )
    harris = corners.reshape(-1, 2) if corners is not None else np.empty((0, 2))
    result = {"Harris": (harris, None)}
    for name, method in (("SIFT", sift), ("ORB", orb)):
        keys, desc = method.detectAndCompute(image, None)
        xy = np.float32([key.pt for key in keys]).reshape(-1, 2)
        result[name] = (xy, desc)
    return result

original = extract(base)
for name, (xy, desc) in original.items():
    info = None if desc is None else (desc.shape, desc.dtype)
    print(name, xy.shape, info)
```

Đầu ra có dạng `Harris (N, 2) None`, `SIFT (N, 2) ((N, 128), float32)` và `ORB (N, 2) ((N, 32), uint8)`. Các giá trị `N` có thể khác nhau giữa phương pháp và phiên bản.

### Ô 3 – Đo khả năng tìm lại điểm trong bán kính 3 pixel

Chạy sau Ô 2. Chiếu điểm gốc bằng ma trận đã biết. Chỉ xét điểm nằm cách mép ảnh đích ít nhất 32 pixel. Một điểm đích có thể được tính cho nhiều điểm gốc gần nhau, vì vậy đây là số đo độ lặp vị trí đơn giản, chưa phải độ đúng ghép điểm.

```python
def nearby_ratio(source, target, matrix, shape, radius=3, margin=32):
    if len(source) == 0:
        return 0, float("nan")
    height, width = shape
    projected = cv.transform(source[None].astype(np.float32), matrix)[0]
    x, y = projected.T
    valid = ((x >= margin) & (x < width - margin)
             & (y >= margin) & (y < height - margin))
    visible = projected[valid]
    if len(visible) == 0:
        return 0, float("nan")
    if len(target) == 0:
        return len(visible), 0.0
    # Giữ đơn vị pixel bằng cách so với bình phương bán kính.
    d2 = ((visible[:, None] - target[None, :]) ** 2).sum(axis=2)
    return len(visible), (d2.min(axis=1) <= radius ** 2).mean()

for label, (image, matrix) in views.items():
    detected = extract(image)
    for name, (points, _) in original.items():
        count, ratio = nearby_ratio(
            points, detected[name][0], matrix, image.shape
        )
        print(f"{label:4s} {name:6s} {count:3d} điểm, tỉ lệ {ratio:.2f}")
```

Ở ảnh gốc, tỉ lệ phải là 1,00 cho cả ba cách nếu có điểm được xét. Với các biến thể, ghi số điểm được xét bên cạnh tỉ lệ vì mẫu số khác nhau. Không suy ra thứ hạng chung từ một ảnh.

Kết quả mẫu ở biến thể thu nhỏ với OpenCV 4.12.

```text
Thu  Harris 182 điểm, tỉ lệ 0.57
Thu  SIFT   400 điểm, tỉ lệ 0.63
Thu  ORB    400 điểm, tỉ lệ 0.94
```

### Ô 4 – Xem vị trí ORB trước và sau khi thu ảnh

Chạy sau Ô 3. Chấm tròn là điểm vừa phát hiện, dấu cộng là vị trí điểm gốc chiếu theo ma trận.

```python
small, matrix = views["Thu"]
found, _ = extract(small)["ORB"]
projected = cv.transform(original["ORB"][0][None], matrix)[0]
plt.figure(figsize=(6, 5))
plt.imshow(small, cmap="gray")
plt.scatter(*found.T, s=10, facecolors="none", edgecolors="yellow",
            label="Phát hiện")
plt.scatter(*projected.T, s=12, marker="+", c="cyan", label="Chiếu gốc")
plt.legend()
plt.axis("off")
plt.show()
```

## Phân tích lỗi

- **Ảnh trơn cho `None` ở bộ mô tả.** Kiểm tra số điểm trước khi ghép. Thử vùng có cấu trúc thay vì hạ ngưỡng vô hạn.
- **Số điểm lớn nhưng nhiều điểm ở cùng một góc ảnh.** Vẽ phân bố điểm và chia ảnh theo ô để kiểm tra vùng nào bị thiếu.
- **Điểm chiếu lệch theo hướng xoay.** Kiểm tra ma trận theo chiều gốc sang đích và thứ tự tọa độ `(x, y)`.
- **Đổi góc nhẹ vẫn hụt nhiều điểm.** Đọc lại tỉ lệ, biên và nội suy. Đổi ánh sáng có cắt ngưỡng hoặc lóe sáng sẽ khác phép nhân đồng đều trong Ô 1.

## Ứng dụng

- Đối chiếu biểu trưng và bao bì trong danh mục hàng hóa.
- Chọn mốc để căn chỉnh ảnh chụp tài liệu nhiều lần.
- Tìm điểm để nối các ảnh có vùng chồng lấn khi chụp toàn cảnh.

## Tóm tắt

- Bộ phát hiện trả điểm, bộ mô tả trả thông tin so sánh quanh điểm.
- Harris dựa trên biến thiên cường độ theo hai hướng.
- SIFT và ORB dùng biểu diễn khác nhau, kéo theo thước đo khoảng cách khác nhau.
- Đo lặp vị trí với phép chiếu đã biết trước khi kết luận về độ đúng ghép cặp.

```text
Điểm → mô tả → khoảng cách → kiểm tra trên ảnh biến đổi
```

## Trắc nghiệm

1. (Hiểu) Detector trả gì trước tiên? A. Hộp toàn vật · B. Vị trí điểm · C. Nhãn ảnh · D. FPS.
2. (Hiểu) Harris cửa sổ cố định đo gì? A. Số màu · B. Mức xám trung vị · C. Biến thiên theo các hướng · D. Khoảng cách Hamming.
3. (Hiểu) ORB mặc định dùng khoảng cách nào? A. Hamming · B. Euclid trên byte · C. Cosine trên tọa độ · D. Khoảng cách theo hàng.
4. (Hiểu) Một dòng SIFT mặc định dài bao nhiêu số? A. 2 · B. 32 · C. 256 · D. 128.
5. (Vận dụng) Hamming của `1010` và `1111` là gì? A. 1 · B. 2 · C. 3 · D. 4.
6. (Vận dụng) Euclid giữa `(1, 2)` và `(4, 6)` bằng gì? A. 5 · B. 7 · C. 25 · D. 3.
7. (Vận dụng) Điểm chiếu cách phát hiện gần nhất đúng 3 pixel. Với điều kiện `<= 3`, điểm được xử lý ra sao? A. Loại · B. Tách thành hai · C. Tính là lặp · D. Bỏ qua theo biên trong mọi trường hợp.
8. (Vận dụng) Ma trận đơn vị chiếu điểm `(12, 40)` tới đâu? A. `(40, 12)` · B. `(0, 0)` · C. `(24, 80)` · D. `(12, 40)`.
9. (Phân tích) Một ảnh báo tỉ lệ lặp 0,90 từ 10 điểm. Muốn so với 0,82 từ 250 điểm nên báo gì? A. Chỉ tỉ lệ cao hơn · B. Cả tỉ lệ, số điểm và điều kiện · C. Chỉ kiểu dữ liệu · D. Chỉ tên detector.
10. (Phân tích) Hai điểm ở hai họa tiết lặp có mô tả gần như giống nhau. Bước nào giúp kiểm tra chúng? A. Tăng độ sáng · B. Đổi tọa độ theo hàng · C. Kiểm tra nhất quán hình học với các cặp khác · D. Đếm byte.

## Bài tập thực hành

### Cơ bản

Sau Ô 2, chọn hai descriptor đầu của ORB. Dùng XOR để tìm bit khác nhau rồi đối chiếu `cv.norm`.

```python
# TODO: XOR hai dòng ORB, bung bit và tính tổng.
```

### Trung bình

Sau Ô 3, thay ảnh camera bằng ảnh coins. Dựng lại biến thể tối và so ba tỉ lệ. [Nguồn ảnh coins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coins)

```python
coins = data.coins()
# TODO: So extract(coins) với bản tối bằng phép chiếu đơn vị.
```

### Thử thách

Thực hiện phép thu theo nhiều tỉ lệ. Tiêu chí là báo số điểm xét, tỉ lệ ở hai bán kính và một hình giải thích vì sao khi nới bán kính tỉ lệ có thể tăng cả với điểm ghép nhầm.

```python
# TODO: So ít nhất ba tỉ lệ thu và hai bán kính.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Detector và descriptor khác nhau thế nào? | Một bên tìm vị trí, một bên mô tả vùng. |
| Vì sao Harris phản hồi mạnh ở góc? | Cửa sổ thay đổi theo nhiều hướng. |
| Khoảng cách mặc định cho SIFT? | Euclid. |
| Khoảng cách mặc định cho ORB? | Hamming. |
| Tỉ lệ lặp cao đã chứng minh cặp ghép đúng chưa? | Chưa, còn cần mô tả và kiểm tra hình học. |

## Đọc thêm và chuẩn bị bài sau

CV1.11 dùng descriptor để đề xuất cặp và kiểm tra cặp bằng hình học. [Đặc trưng 2D trong OpenCV](https://docs.opencv.org/4.x/da/d9b/group__features2d.html)

## Đáp án và lời giải

1. **B.** Điểm có tọa độ. A là hộp, C là nhãn, D là tốc độ.
2. **C.** Harris dùng gradient quanh điểm. A và B là thống kê khác, D so bit.
3. **A.** Đếm bit khác. B so giá trị byte, C và D so vị trí.
4. **D.** SIFT trả 128 giá trị. A là số tọa độ, B và C liên quan số byte và bit ORB.
5. **B.** Hai bit cuối khác. A đếm thiếu, C và D đếm thêm bit trùng.
6. **A.** Căn của 9 + 16. B là tổng chênh tuyệt đối, C là bình phương khoảng cách, D chỉ một trục.
7. **C.** Bán kính gồm biên nếu điểm nằm trong vùng xét. A dùng dấu nhỏ hơn, B tự tạo điểm, D suy diễn điều kiện vùng.
8. **D.** Phép đơn vị giữ vị trí. A hoán trục, B đưa về gốc, C nhân đôi.
9. **B.** Có ngữ cảnh để đọc tỉ lệ. A thiếu mẫu số, C và D thiếu kết quả.
10. **C.** Hình học kiểm tra nhóm cặp có cùng phép biến đổi hay không. A, B và D chưa kiểm tra nhất quán.

### Lời giải thực hành

Chạy sau các ô chính. Với thử thách, nới bán kính không thể giảm tỉ lệ trên cùng tập điểm và nội dung. Xem các mốc gần nhau trong hình để hiểu tỉ lệ tăng có thể kèm nhầm.

```python
desc = original["ORB"][1]
print(np.unpackbits(np.bitwise_xor(desc[0], desc[1])).sum())
print(cv.norm(desc[0], desc[1], cv.NORM_HAMMING))

coins = data.coins()
dark = (coins.astype(float) * 0.55).astype(np.uint8)
dark_features = extract(dark)
for name, (points, _) in extract(coins).items():
    count, score = nearby_ratio(
        points, dark_features[name][0], identity, dark.shape
    )
    print(f"{name}: {count} điểm, tỉ lệ {score:.2f}")

for factor in (0.55, 0.70, 0.85):
    transform = cv.getRotationMatrix2D(center, 0, factor)
    reduced = cv.warpAffine(base, transform, (w, h))
    targets = extract(reduced)
    for name, (points, _) in original.items():
        scores = [nearby_ratio(points, targets[name][0], transform,
                               reduced.shape, radius=r) for r in (2, 5)]
        print(factor, name, scores[0][0],
              [round(float(score), 2) for _, score in scores])
```

Dùng hình Ô 4 để chọn một dấu cộng gần vài chấm tròn. Phóng to vùng đó và vẽ hai vòng tròn bán kính 2 và 5 pixel quanh dấu cộng. Khi vòng lớn chạm thêm chấm tròn, thước đo tăng dù chưa xác nhận đó là cùng một mốc.
