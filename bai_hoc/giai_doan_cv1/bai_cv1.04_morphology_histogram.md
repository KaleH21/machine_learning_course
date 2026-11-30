# Bài CV1.4 – Hình thái học và histogram

> **CV1 · 2 buổi** · Buổi 1 chỉnh mặt nạ theo hình dạng. Buổi 2 dùng histogram để phân tích và điều chỉnh tương phản.

## Sau bài này bạn có thể

- Tính tay phép co và giãn trên một cửa sổ nhỏ.
- Chọn phép mở hoặc đóng theo lỗi của mặt nạ và kiểm tra vật có bị nhập hoặc mất.
- Tính histogram, tần suất tích lũy và minh họa cân bằng histogram bằng số.
- So ảnh gốc, cân bằng toàn cục và CLAHE rồi quyết định có dùng trước phân ngưỡng hay không.

## Ôn nhanh

2 buổi. Buổi 1 thử kernel theo kích thước đốm, lỗ và khe thật. Buổi 2 đo ảnh hưởng của cân bằng tương phản.

CV1.2 tách tiền cảnh và CV1.3 đếm đường bao. Bài 1.7 đã dùng tần suất để mô tả dữ liệu.

## Tình huống thực tế

Mặt nạ linh kiện có một đốm trắng rời và một lỗ nhỏ ngay giữa vật. Trên ảnh gốc, linh kiện chỉ sáng hơn nền một ít. Bạn sẽ sửa lỗi hình dạng trên mặt nạ, rồi thử một phép riêng trên ảnh xám để hiểu liệu tương phản có đang là nguyên nhân.

## Trực giác

Hãy tưởng tượng trượt một con dấu trên ảnh. Phép co chỉ giữ tâm ở nơi hình con dấu nằm hoàn toàn trong vùng trắng. Phép giãn cho phép vùng trắng vươn ra tới mọi tâm mà dấu chạm vào. Histogram giống bảng chấm công của các mức xám. Nó kể mức nào xuất hiện nhiều, còn vị trí các điểm ảnh phải xem trên ảnh.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Structuring element | Phần tử cấu trúc | Kernel hình chữ thập dùng tâm và bốn láng giềng sát. |
| Erosion · Dilation | Co · Giãn | Co bỏ phần nhô nhỏ. Giãn lấp khe hẹp. |
| Opening · Closing | Mở · Đóng | Mở co rồi giãn. Đóng giãn rồi co. |
| Histogram · Bin | Biểu đồ tần suất · khoảng đếm | Bin mức 80 chứa số pixel có giá trị 80 khi dùng 256 bin. |
| Histogram equalization | Cân bằng histogram | Ánh xạ các mức xám để sử dụng dải hiển thị rộng hơn. |

### Dọn hình dạng bằng min và max

Với mặt nạ 0/255, phép co lấy giá trị nhỏ nhất trong các ô được kernel chọn. Phép giãn lấy lớn nhất. Cho cửa sổ một chiều `[0,255,255]` và kernel ba ô liền nhau. Đầu ra tại tâm là 0 nếu co và 255 nếu giãn. Phép hình thái học này chọn trực tiếp một mức xám trong cửa sổ.

Phép mở có thể xóa đốm trắng nhỏ hơn kernel hoặc đứt một cầu mảnh. Nó cũng có thể xóa vật thật nhỏ. Phép đóng có thể lấp lỗ nhỏ hoặc nối khe hẹp. Nó cũng có thể nhập hai vật ở gần nhau. Kích thước kernel đo bằng pixel, cần chọn theo kích thước lỗ, đốm và vật ở độ phân giải đang dùng. Hình chữ nhật 3 × 3 xét cả bốn góc, hình chữ thập 3 × 3 bỏ các góc. Khi chỉnh `iterations`, phạm vi tác động thay đổi. Với phép mở và hai lượt, OpenCV co hai lần rồi giãn hai lần.

**Connected component** (thành phần liên thông) là nhóm pixel trắng nối được với nhau. Chẳng hạn hai vùng trắng cách nhau bốn cột đen tạo hai thành phần. Trong Ô 2, `connectedComponents` đếm các nhóm với liên thông 8, cho phép nối qua cạnh hoặc góc, rồi ta trừ một nhãn nền.

### Từ số pixel đến phân bố tích lũy

Histogram với 256 bin đếm mỗi mức 8 bit một lần. Với `[10,10,20,40]`, số đếm tại 10, 20, 40 là 2, 1, 1. Tổng là 4 pixel. Chia cho 4 cho tần suất 50%, 25%, 25%. Hàm phân phối tích lũy (cumulative distribution function, CDF) cho biết tỉ lệ pixel có mức không vượt quá giá trị đang xét. CDF tại 20 là `(2+1)/4 = 0,75`. Dãy `[40,10,10,20]` có histogram y hệt dù thứ tự đã đổi.

Cân bằng histogram toàn ảnh, với ảnh có nhiều hơn một mức, ánh xạ xấp xỉ `255 × (F(v)−Fmin)/(1−Fmin)`. `v` là mức gốc, `F(v)` là CDF ở mức đó, `Fmin` là CDF dương đầu tiên. Hai CDF là tỉ lệ không đơn vị. Với ví dụ trên, `Fmin=0,5` nên mức 20 thành khoảng `255 × (0,75−0,5)/(1−0,5) ≈ 128`. Đầu ra vẫn là ảnh 8 bit. Phép này có thể kéo giãn nhiễu hoặc làm vài vùng thay đổi mạnh.

**CLAHE** (cân bằng histogram thích nghi có giới hạn tương phản) làm việc theo các ô ảnh, giới hạn ảnh hưởng của các bin lớn rồi nội suy giữa ô. Ví dụ vùng linh kiện tối có thể hiện rõ thêm dù có vùng rất sáng bên cạnh. `tileGridSize=(4,4)` nghĩa là chia lưới 4 cột × 4 hàng ô, còn `clipLimit` điều chỉnh giới hạn tương phản trong OpenCV. Đánh giá kết quả trên nhiệm vụ, chẳng hạn tách được vật sau ngưỡng, bên cạnh việc nhìn ảnh rõ hơn.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các hình được tạo từ dữ liệu của bài.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "opencv-python-headless<5" matplotlib scikit-image
```

### Ô 1 – Nạp thư viện

Ô đầu tiên. Nạp các thư viện dùng trong cả hai buổi.

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
```

### Ô 2 – Đo lỗi hình dạng trước và sau khi dọn

Sau Ô 1. Mặt nạ tự tạo có hai vật, một lỗ và một đốm. Các mẫu nằm xa biên ảnh.

```python
truth = np.zeros((85, 130), np.uint8)
truth[25:60, 25:63] = 255
truth[25:60, 67:105] = 255
noisy = truth.copy()
noisy[10, 10] = 255
noisy[40, 40] = 0
kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
eroded = cv.erode(noisy, kernel)
dilated = cv.dilate(noisy, kernel)
opened = cv.morphologyEx(noisy, cv.MORPH_OPEN, kernel)
fixed = cv.morphologyEx(opened, cv.MORPH_CLOSE, kernel)
wide = cv.getStructuringElement(cv.MORPH_RECT, (7, 7))
merged = cv.morphologyEx(opened, cv.MORPH_CLOSE, wide)

for name, image in [("Gốc", noisy), ("Mở", opened), ("Đã đóng", fixed),
                    ("Đóng rộng", merged)]:
    n, _ = cv.connectedComponents(image)
    # Trừ 1 vì OpenCV tính nền là một nhãn.
    print(name, "vùng:", n-1, "pixel sai:", np.count_nonzero(image != truth))
```

```text
Gốc vùng: 3 pixel sai: 2
Mở vùng: 2 pixel sai: 1
Đã đóng vùng: 2 pixel sai: 0
Đóng rộng vùng: 1 pixel sai: 140
```

### Ô 3 – Quan sát tác động của kernel

Sau Ô 2. So khe giữa hai vật ở ảnh đã đóng 3 × 3 và đóng 7 × 7.

```python
fig, axes = plt.subplots(2, 3, figsize=(10, 5))
images = [noisy, eroded, dilated, opened, fixed, merged]
titles = ["Mặt nạ lỗi", "Co", "Giãn", "Mở", "Mở rồi đóng 3", "Mở rồi đóng 7"]
for ax, image, title in zip(axes.flat, images, titles):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

### Ô 4 – Tính histogram bằng NumPy và OpenCV

Sau Ô 1. Kiểm tra số đếm và CDF trên bốn pixel trước khi xem ảnh lớn.

```python
samples = np.array([[10, 10, 20, 40]], np.uint8)
hist = np.bincount(samples.ravel(), minlength=256)
cv_hist = cv.calcHist([samples], [0], None, [256], [0, 256]).ravel()
assert np.array_equal(hist, cv_hist)
cdf = np.cumsum(hist) / hist.sum()
print("Số đếm:", hist[[10, 20, 40]])
print("CDF:", cdf[[10, 20, 40]])
print("Sau cân bằng:", cv.equalizeHist(samples)[0])
```

```text
Số đếm: [2 1 1]
CDF: [0.5  0.75 1.  ]
Sau cân bằng: [  0   0 128 255]
```

### Ô 5 – So tương phản toàn cục và cục bộ

Sau Ô 4. Ảnh xám từ scikit-image được nén dải sáng để tạo ví dụ tương phản thấp. Trục ngang là mức xám, trục dọc là số pixel. [Nguồn ảnh camera](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera)

```python
from skimage import data

gray = (80 + data.camera().astype(np.float32) * 0.25).astype(np.uint8)
global_eq = cv.equalizeHist(gray)
clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
local_eq = clahe.apply(gray)
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for i, (image, title) in enumerate(zip(
    [gray, global_eq, local_eq], ["Tương phản thấp", "Toàn cục", "CLAHE"]
)):
    axes[0, i].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0, i].set_title(title)
    axes[0, i].axis("off")
    axes[1, i].plot(np.bincount(image.ravel(), minlength=256))
    axes[1, i].set(xlim=(0, 255), xlabel="Mức xám", ylabel="Số pixel")
plt.tight_layout()
plt.show()
```

### Ô 6 – Đo tương phản và phần ảnh nằm gần hai đầu dải

Sau Ô 5. Cùng một ảnh xám được xử lý theo ba cách. Dùng khoảng P90 − P10, tức mức xám ở phân vị 90 trừ phân vị 10, để so độ dãn của phần giữa phân bố. Ví dụ P10 là 40 và P90 là 100 thì khoảng bằng 60 mức xám.

```python
for name, image in (("Gốc", gray), ("Toàn cục", global_eq),
                    ("CLAHE", local_eq)):
    p10, p90 = np.percentile(image, [10, 90])
    near_ends = np.mean((image <= 5) | (image >= 250))
    print(f"{name}: dải giữa {p90 - p10:.1f}, gần biên {near_ends:.1%}")
```

```text
Gốc: dải giữa 47.0, gần biên 0.0%
Toàn cục: dải giữa 210.0, gần biên 2.6%
CLAHE: dải giữa 64.0, gần biên 0.0%
```

**Tự kiểm tra.** Đối chiếu số đo với hai vùng nhỏ trong hình Ô 5. Khoảng toàn ảnh lớn hơn vẫn có thể đi kèm nhiễu hoặc mất chi tiết ở một vùng, nên ghi riêng vùng quan sát trước khi chọn cách tăng tương phản.

## Phân tích kết quả và lỗi

Kernel 3 × 3 sửa đúng hai pixel lỗi và giữ hai vật. Kernel 7 × 7 lấp luôn khe 4 cột trong cả 35 hàng. Vì thế mặt nạ sai thêm 140 pixel và số vùng rơi xuống 1. Với histogram của ảnh camera, đối chiếu cả biểu đồ và hình ở cùng thang 0–255 để thấy mức độ dãn tương phản của từng phép.

| Dấu hiệu | Kiểm tra và cách sửa |
|---|---|
| Đốm biến mất và vật nhỏ cũng mất | So kích thước vật với kernel mở. Giảm kernel hoặc lọc theo diện tích có kiểm chứng. |
| Hai linh kiện dính nhau | So độ rộng khe với kernel đóng. Thử kernel nhỏ hơn. |
| Ảnh xám tự co thang hiển thị | Đặt cùng vmin và vmax khi so ảnh để thấy thay đổi thật. |
| Cân bằng làm nền hạt rõ hơn | So vùng nền trước và sau. Giảm giới hạn CLAHE hoặc giữ ảnh gốc nếu ngưỡng hoạt động tốt hơn. |
| Histogram đẹp nhưng mặt nạ sai | Mở ảnh kết quả và kiểm tra pixel vật cùng nền. Histogram gộp mọi vị trí. |

## Ứng dụng thực tế

- Kiểm tra sản xuất dùng phép mở để bỏ đốm ảnh, rồi đo kích thước vật.
- Quét tài liệu dùng phép đóng để nối khe mảnh trong nét chữ trước nhận dạng.
- Bảo tồn ảnh khảo sát CLAHE để đọc chi tiết ở vùng tối, đồng thời lưu bản gốc.

## Tóm tắt

1. Co và giãn dùng min và max theo phần tử cấu trúc.
2. Mở giảm đốm trắng, đóng lấp khe hoặc lỗ nhỏ.
3. Kernel lớn có thể xóa hoặc nhập vật.
4. Histogram đếm cường độ, CDF cộng dồn tần suất.
5. Kiểm tra ảnh và chất lượng mặt nạ khi tăng tương phản.

```text
Ảnh xám → histogram → cân nhắc tăng tương phản → tạo mặt nạ
Mặt nạ  → mở/đóng  → kiểm tra số vùng và hình dạng
```

## Trắc nghiệm

### Nhớ và hiểu

1. Erosion trên tiền cảnh trắng lấy đại lượng nào? **A.** Min · **B.** Max · **C.** Trung bình · **D.** Tổng
2. Thứ tự của phép đóng là gì? **A.** Co → giãn · **B.** Giãn → co · **C.** Co → co · **D.** Giãn → giãn
3. Tổng số đếm ở mọi bin của histogram đầy đủ bằng gì? **A.** 255 · **B.** Số kênh · **C.** Số pixel được xét · **D.** Kích thước kernel
4. CLAHE chia ảnh thành gì? **A.** Các lớp màu · **B.** Các đường bao · **C.** Các tệp khác nhau · **D.** Các ô cục bộ

### Vận dụng

5. Cửa sổ [0,255,0] cho kết quả giãn ở tâm là gì? **A.** 0 · **B.** 85 · **C.** 255 · **D.** 1
6. Với [10,10,20,40], CDF tại 20 là gì? **A.** 0,25 · **B.** 0,50 · **C.** 0,75 · **D.** 1,00
7. Cần bỏ đốm trắng nhỏ rời vật. Thử gì trước? **A.** Mở với kernel vừa phải · **B.** Đóng với kernel lớn · **C.** Đổi sang RGB · **D.** Đảo vị trí ảnh
8. Lấp lỗ 1 pixel đen trong mảng trắng lớn, chọn gì? **A.** Mở 3 × 3 · **B.** Đóng 3 × 3 · **C.** Chỉ co · **D.** Histogram

### Phân tích

9. Hai ảnh có cùng histogram. Kết luận nào chắc chắn? **A.** Từng pixel giống nhau · **B.** Hai ảnh cùng đường bao · **C.** Số đếm ở từng bin giống nhau · **D.** Hai vật nằm cùng vị trí
10. Đóng làm số vật từ hai xuống một. Nên kiểm tra gì? **A.** Các vùng có dính vì khe quá hẹp so với kernel · **B.** Đổi nhãn ảnh sang RGB · **C.** Tăng clipLimit luôn phục hồi · **D.** Đổi kiểu đầu ra sang float

## Bài tập thực hành

### Bài 1 · Tìm lỗi còn lại sau phép mở

Sau Ô 2. In giá trị tại đốm (10,10) và lỗ (40,40) trước mở, sau mở và sau đóng.

```python
# TODO: Đọc đúng hai tọa độ ở ba mặt nạ.
```

### Bài 2 · Chọn tăng tương phản trên ảnh tài liệu

Sau Ô 4. Dùng ảnh page. Áp dụng Otsu đảo lên ảnh gốc và ảnh CLAHE. Kiểm tra chữ và nền ở hai vị trí. [Nguồn ảnh page](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.page)

```python
from skimage import data
page = data.page()
# TODO: So hai mặt nạ Otsu đảo với cùng cách hiển thị.
```

### Bài 3 · Tìm kích thước đóng an toàn

Sau Ô 2. Thử ít nhất ba kích thước kernel đóng. Báo số vùng, pixel lỗi, và cấu hình nhỏ nhất phục hồi mặt nạ chuẩn.

```python
# TODO: Chạy phép đóng trên opened và so với truth.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Vùng trắng co khi nào? | Khi một ô được xét chạm nền. |
| Mở theo thứ tự nào? | Co rồi giãn. |
| Đóng theo thứ tự nào? | Giãn rồi co. |
| CDF tại v cho biết gì? | Tỉ lệ pixel có mức không vượt v. |
| Vì sao histogram không chỉ vị trí vật? | Nó đếm theo mức xám, bỏ tọa độ. |

## Đọc thêm và chuẩn bị bài sau

Nếu một vật trông to nhỏ khác nhau vì góc chụp, có thể đưa các ảnh về cùng mặt phẳng trước khi chọn kernel không? CV1.5 sẽ thử chỉnh phối cảnh. [Phép hình thái học trong OpenCV](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)

## Đáp án và lời giải

### Trắc nghiệm

1. **A** — Co giữ cực tiểu trong kernel. B là giãn, C là lọc trung bình, D chưa chọn min.
2. **B** — Đóng giãn trước và co sau. A là mở, C và D chỉ lặp một phép.
3. **C** — Mỗi pixel đóng góp một lần. A là cực đại 8 bit, B và D không quyết định tổng.
4. **D** — CLAHE xử lý theo ô. A, B và C không phải cách chia không gian của thuật toán.
5. **C** — Giãn lấy max=255. A là min, B là trung bình, D không phải mức pixel đầu vào lớn nhất.
6. **C** — Ba trên bốn giá trị không vượt 20. A chỉ đếm riêng mức 20, B đếm đến 10, D đếm đến 40.
7. **A** — Mở có thể xóa đốm. B có thể lấp khe hoặc nhập vùng, C và D giữ đốm.
8. **B** — Đóng lấp lỗ nhỏ. A chủ yếu giảm đốm trắng, C nới lỗ đen, D chỉ đếm.
9. **C** — Histogram gộp vị trí. A, B và D cần biết sắp xếp không gian.
10. **A** — Giãn có thể bắc cầu rồi phép co giữ cầu đó. B và D không tách vùng, C là thao tác tương phản khác.

### Bài 1 · Tìm lỗi còn lại sau phép mở

Đốm mất sau mở. Lỗ chỉ được lấp ở lần đóng.

```python
for image in (noisy, opened, fixed):
    print(image[10, 10], image[40, 40])
```

### Bài 2 · Chọn tăng tương phản trên ảnh tài liệu

Nếu CLAHE tạo thêm đốm ở vùng nền, hãy ghi rõ vùng nào và cân nhắc ngưỡng cục bộ như CV1.2.

```python
from skimage import data
page = data.page()
contrast = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(page)
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
for ax, image in zip(axes, (page, contrast)):
    t, mask = cv.threshold(image, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    ax.imshow(mask, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"Ngưỡng {t:.0f}")
    ax.axis("off")
plt.show()
```

### Bài 3 · Tìm kích thước đóng an toàn

Kernel 3 × 3 lấp lỗ đơn và giữ khe bốn cột. Kernel 7 × 7 nhập vùng.

```python
for k in (1, 3, 5, 7):
    element = cv.getStructuringElement(cv.MORPH_RECT, (k, k))
    result = cv.morphologyEx(opened, cv.MORPH_CLOSE, element)
    n, _ = cv.connectedComponents(result)
    print(k, n-1, np.count_nonzero(result != truth))
```
