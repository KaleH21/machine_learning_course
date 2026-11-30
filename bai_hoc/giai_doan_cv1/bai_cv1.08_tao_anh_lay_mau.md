# Bài CV1.8 – Quá trình tạo ảnh và lấy mẫu

## Sau bài này bạn có thể

- Giải thích vì sao cùng một vật có thể cho các mức pixel khác nhau.
- Tính thử ánh xạ gamma và lượng tử hóa bằng số nhỏ.
- Đo sai lệch khi thu nhỏ một họa tiết bằng hai cách lấy mẫu.

## Ôn nhanh

Ôn cường độ pixel ở CV1.1, lọc ở CV1.2 và nội suy khi thu nhỏ ở CV1.5. Buổi 1 tìm hiểu cách tạo ảnh. Buổi 2 đo răng cưa và thử khử răng cưa.

## Tình huống thực tế

Hai ảnh chụp cùng tấm vải cho kết quả khác nhau. Ảnh thứ nhất bị cháy ở vùng sáng, ảnh thứ hai xuất hiện sọc lớn dù vải chỉ có các sợi nhỏ. Trước khi viết thuật toán, hãy xác định hiện tượng nào xảy ra khi ghi ánh sáng và hiện tượng nào xảy ra khi lấy mẫu.

## Trực giác

Hãy tưởng tượng từng ô cảm biến là một cốc hứng mưa. Mưa càng mạnh hoặc hứng càng lâu, cốc càng đầy. Cốc đầy thì mưa thêm cũng cho cùng mức đọc. Khi chỉ ghi mức nước theo vạch, hai cốc gần bằng nhau có thể được ghi cùng một số. Khi bỏ qua nhiều cốc giữa hai lần đọc, ta có thể bỏ lỡ quy luật phân bố ban đầu.

## Lý thuyết và ví dụ tính tay

### Từ cảnh đến giá trị lưu trong ảnh

| Thuật ngữ | Nghĩa và ví dụ |
|---|---|
| Illumination (chiếu sáng) | Ánh sáng tới vật. Bật thêm đèn làm tờ giấy nhận nhiều ánh sáng hơn. |
| Reflectance (độ phản xạ) | Phần ánh sáng tới được bề mặt phản xạ theo mô hình đơn giản. Tờ giấy trắng thường phản xạ nhiều hơn bìa đen. |
| Exposure (phơi sáng) | Lượng sáng tích lũy trong khi ghi ảnh. Tăng gấp đôi thời gian hứng trong cùng điều kiện làm tín hiệu tuyến tính tăng gần gấp đôi trước khi bão hòa. |
| Clipping (cắt ngưỡng) | Giá trị vượt dải bị đưa về biên. Hai vùng sáng khác nhau có thể cùng thành trắng. |
| Gamma encoding (mã hóa gamma) | Ánh xạ phi tuyến trước khi lưu. Trong mô hình căn bậc hai, tín hiệu tuyến tính 0,25 thành 0,5. |
| Quantization (lượng tử hóa) | Làm tròn tín hiệu về các mức rời rạc. Mã 2 bit chỉ có bốn mức từ 0 đến 3. |

Mô hình xám đơn giản dùng `l = min(1, k * E * r * t)`. `E` là độ rọi tính bằng lux, `r` là tỉ lệ phản xạ từ 0 đến 1, `t` tính bằng giây và `k` là hệ số quy đổi tính bằng 1/(lux·giây). `l` là tín hiệu chuẩn hóa. Với `E = 100`, `r = 0,5`, `t = 0,01`, `k = 1`, ta được `l = 0,5`. Tăng `t` lên 0,03 giây cho giá trị trước khi cắt là 1,5 và sau khi cắt là 1. Camera thật còn phụ thuộc ống kính, phổ ánh sáng, nhiễu và xử lý nội bộ.

Đặt `g = sqrt(l)` để mô phỏng gamma và `q = round((2**b - 1) * g)` để lưu `b` bit. `l` và `g` nằm trong [0, 1], `q` là mã nguyên. Nếu `l = 0,25` và `b = 3`, `g = 0,5` và giá trị trước khi làm tròn là 3,5, được lưu thành 4. Căn bậc hai ở đây là mô hình dạy học. Đường mã hóa sRGB thực tế có hai đoạn.

### Lấy mẫu và khử răng cưa

**Sampling (lấy mẫu)** là ghi tín hiệu ở các vị trí trên lưới pixel. **Aliasing (răng cưa hoặc tần số giả)** xuất hiện khi chi tiết quá dày so với lưới mới. Dãy xen kẽ `[0, 255, 0, 255]` lấy mỗi mẫu thứ hai cho `[0, 0]` hoặc `[255, 255]`, tùy điểm bắt đầu. **Anti-aliasing (khử răng cưa)** làm yếu chi tiết quá sát trước hoặc trong lúc lấy mẫu. Trung bình mỗi cặp cho giá trị 127,5. Mốc Nyquist bằng một nửa tần số lấy mẫu, tức 0,5 chu kỳ trên mỗi mẫu trên lưới đang xét. Chi tiết vượt mốc có thể hiện thành sọc thưa giả.

```text
Cảnh → ánh sáng phản xạ → tích lũy trên cảm biến → tín hiệu lấy mẫu
Tín hiệu → ánh xạ độ sáng → lượng tử hóa → mã pixel
Ảnh đã có → giảm chi tiết cao tần → lưới ảnh nhỏ hơn
```

## Thực hành trên Colab

### Ô chuẩn bị – Cài thư viện nếu thiếu

Nếu notebook mới báo thiếu thư viện, chạy ô cài đặt riêng rồi chạy lại từ Ô 1. Bỏ qua nếu các thư viện đã có sẵn.

```python
%pip install "opencv-python-headless<5" matplotlib scikit-image
```

### Ô 1 – Mô phỏng hai lần phơi sáng

Chạy trong notebook mới. Các mẫu là dữ liệu tự tạo. In tín hiệu trước khi cắt và mã 3 bit của từng mức.

```python
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

reflectance = np.array([0.125, 0.25, 0.5, 1.0])
for exposure in (1.0, 3.0):
    # Giữ bề mặt cố định và chỉ đổi hệ số phơi sáng.
    linear = exposure * reflectance
    encoded = np.sqrt(np.clip(linear, 0, 1))
    codes = np.rint(7 * encoded).astype(np.uint8)
    print(exposure, linear.tolist(), codes.tolist())
```

```text
1.0 [0.125, 0.25, 0.5, 1.0] [2, 4, 5, 7]
3.0 [0.375, 0.75, 1.5, 3.0] [4, 6, 7, 7]
```

### Ô 2 – Thu nhỏ vải sọc với hai pha lấy mẫu

Chạy sau Ô 1. Đầu vào có shape `(64, 64)`, đầu ra `(32, 32)`. So sai lệch trung bình so với mức đích 127,5.

```python
stripes = np.tile(np.array([0, 255], np.uint8), (64, 32))
direct = stripes[::2, ::2]
shifted = stripes[::2, 1::2]
area = cv.resize(stripes, (32, 32), interpolation=cv.INTER_AREA)

fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, name, view in zip(
    axes, ("Pha 0", "Pha 1", "Trung bình vùng"), (direct, shifted, area)
):
    # Khóa dải hiển thị để ba ảnh so được bằng mắt.
    ax.imshow(view, cmap="gray", vmin=0, vmax=255)
    ax.set_title(name)
    ax.axis("off")
    print(name, view.shape, np.abs(view.astype(float) - 127.5).mean())
plt.show()
```

```text
Pha 0 (32, 32) 127.5
Pha 1 (32, 32) 127.5
Trung bình vùng (32, 32) 0.5
```

## Phân tích lỗi

| Dấu hiệu | Cách kiểm tra và xử lý |
|---|---|
| Hai vùng sáng có cùng mã cực đại | Kiểm tra ảnh phơi sáng thấp hơn. Sau khi bão hòa, giảm độ sáng bằng phần mềm vẫn giữ hai vùng cùng mức. |
| Dải chuyển màu thành từng bậc | Đếm số mã phân biệt. Giữ độ chính xác cao trong xử lý và làm tròn ở bước xuất. |
| Đổi điểm bắt đầu thì sọc đổi hẳn | Thử hai pha ở cùng kích thước. Dùng lấy trung bình vùng hoặc lọc thấp trước khi thu nhỏ ảnh cường độ. |

## Ứng dụng

- Kiểm định dệt may dùng nhiều mức phơi sáng để phân biệt chi tiết vải với vùng phản sáng.
- Hệ thống đọc tài liệu thu nhỏ ảnh minh họa và soi chữ nhỏ để kiểm tra hiệu ứng của lọc.
- Bản đồ số tạo các mức thu phóng, mỗi mức dùng ảnh đã được lấy mẫu phù hợp.

## Tóm tắt

- Ánh sáng, bề mặt và thời gian phơi sáng cùng ảnh hưởng tới tín hiệu.
- Mã hóa gamma thay đổi quan hệ giữa tín hiệu tuyến tính và mã lưu.
- Lấy mẫu thưa cần đi kèm kiểm soát chi tiết cao tần.

```text
Tạo ảnh → phơi sáng → cắt và mã hóa
Thu nhỏ → chọn lưới → kiểm tra pha → lọc nếu cần
```

## Trắc nghiệm

1. (Hiểu) Mã 3 bit có bao nhiêu mức? A. 3 · B. 7 · C. 8 · D. 16.
2. (Hiểu) Khi cắt ở 1, tín hiệu 1,2 và 1,5 trở thành gì? A. 1 và 1 · B. 0 và 1 · C. 1,2 và 1,5 · D. 0,2 và 0,5.
3. (Hiểu) Gamma trong mô hình trên đổi gì? A. Số hàng · B. Tọa độ · C. Nhịp video · D. Quan hệ tín hiệu và mã.
4. (Hiểu) Aliasing có thể tạo ra gì? A. Thêm bit · B. Sọc giả · C. Thêm kênh · D. Thay thời gian phơi sáng.
5. (Vận dụng) Căn của tín hiệu 0,36 bằng bao nhiêu? A. 0,6 · B. 0,18 · C. 0,36 · D. 1.
6. (Vận dụng) Mã 2 bit lớn nhất là gì? A. 1 · B. 2 · C. 3 · D. 4.
7. (Vận dụng) Trung bình cặp `[0, 200]` là bao nhiêu? A. 0 · B. 200 · C. 50 · D. 100.
8. (Vận dụng) Lấy `v[1::2]` từ `[0, 255, 0, 255]` được gì? A. `[0, 0]` · B. `[255, 255]` · C. `[0, 255]` · D. `[127,5]`.
9. (Phân tích) Vùng trắng bị cắt cần kiểm tra bằng gì? A. Tăng sáng ảnh lưu · B. Đổi kích thước · C. Chụp lại với phơi sáng thấp hơn · D. Đổi màu hiển thị.
10. (Phân tích) Mặt nạ nhãn 0 và 3 cần thu nhỏ bằng cách nào để giữ tập mã? A. Láng giềng gần nhất · B. Trung bình trực tiếp · C. Nội suy tuyến tính · D. Mã hóa gamma.

## Bài tập thực hành

### Cơ bản

Sau Ô 1, dùng bốn mức tín hiệu trên và tính mã 2 bit. Gợi ý lấy căn rồi nhân với mức lớn nhất.

```python
# TODO: Tính bốn mã 2 bit với phơi sáng 1.
```

### Trung bình

Sau Ô 2, thu ảnh mẫu `camera` xuống một phần tư. Đặt hai ảnh cạnh nhau và chọn một vùng có chi tiết lặp để đối chiếu. [Nguồn ảnh camera](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera)

```python
from skimage import data

camera = data.camera()
# TODO: So lấy cách bước 4 và trung bình vùng ở cùng shape.
```

### Thử thách

Tạo một họa tiết 2D khác. Tiêu chí là ghi rõ kích thước đầu vào, kích thước đầu ra và độ chênh trung bình giữa hai pha trước và sau khi lọc.

```python
# TODO: Tạo họa tiết và đo độ chênh giữa hai pha.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Đại lượng nào tăng khi hứng sáng lâu hơn? | Phơi sáng. |
| Vì sao hai vùng có cùng mã trắng? | Cả hai có thể đã vượt dải ghi. |
| Gamma làm gì? | Ánh xạ phi tuyến mức tín hiệu. |
| 8 bit cho bao nhiêu mức? | 256. |
| Cách kiểm tra sọc giả nhanh? | Đổi pha lấy mẫu và so kết quả. |

## Đọc thêm và chuẩn bị bài sau

CV1.9 sẽ chỉ ra cách nhìn các sọc theo tần số. Nếu sọc ngang và sọc dọc có cùng khoảng cách, chúng sẽ nằm ở đâu trong hai biểu diễn? [Computer Vision: Algorithms and Applications](https://szeliski.org/Book/)

## Đáp án và lời giải

1. **C.** Có 8 mã. A là số bit, B là mã lớn nhất, D cần 4 bit.
2. **A.** Cả hai vượt 1. B đổi sai mức, C giữ nguyên, D lấy phần dư.
3. **D.** Gamma đổi giá trị. A, B là thuộc tính lưới, C thuộc video.
4. **B.** Lưới thưa có thể hiện sọc giả. A, C và D là các tham số khác.
5. **A.** 0,6 nhân chính nó bằng 0,36. B, C và D có bình phương lần lượt 0,0324, 0,1296 và 1.
6. **C.** Bốn mã chạy 0–3. A và B bỏ mã hợp lệ, D là số mức.
7. **D.** Tổng 200 chia 2. A và B là đầu mút, C chia cho 4.
8. **B.** Lấy chỉ số 1 và 3. A thuộc pha 0, C lấy hai phần tử kề, D là trung bình.
9. **C.** Lần chụp mới có thể giữ chi tiết. A, B và D chỉ biến đổi dữ liệu đã lưu.
10. **A.** Chép một mã sẵn có. B và C có thể sinh giá trị giữa hai mã, D đổi giá trị mã.

### Lời giải thực hành

Chạy sau các ô chính. Với ảnh camera, so cùng dải hiển thị để nhìn đường biên và họa tiết nhỏ.

```python
from skimage import data

print(np.rint(3 * np.sqrt(reflectance)).astype(int).tolist())
camera = data.camera()
h, w = camera.shape
small = cv.resize(camera, (w // 4, h // 4), interpolation=cv.INTER_AREA)
fig, axes = plt.subplots(1, 2)
for ax, image in zip(axes, (camera[::4, ::4], small)):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")
plt.show()
```

```text
[1, 2, 2, 3]
```

Ví dụ thử thách dùng bàn cờ chu kỳ 2 pixel. Dịch một pixel đảo trắng và đen. Mỗi khối 2 × 2 vẫn có cùng trung bình.

```python
y, x = np.indices((64, 64))
board = (255 * ((x + y) % 2)).astype(np.uint8)
phase = np.roll(board, 1, axis=1)
a = board[::2, ::2].astype(float)
b = phase[::2, ::2].astype(float)
aa = cv.resize(board, (32, 32), interpolation=cv.INTER_AREA)
bb = cv.resize(phase, (32, 32), interpolation=cv.INTER_AREA)
print(np.abs(a - b).mean(), np.abs(aa.astype(float) - bb).mean())
```

```text
255.0 0.0
```
