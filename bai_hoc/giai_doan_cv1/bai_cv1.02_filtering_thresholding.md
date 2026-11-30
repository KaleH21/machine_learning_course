# Bài CV1.2 – Filtering và Thresholding

> **CV1 · 2 buổi** · Buổi 1 chọn bộ lọc theo loại nhiễu. Buổi 2 chọn ngưỡng theo điều kiện chiếu sáng.

## Sau bài này bạn có thể

- Tính tay đầu ra của bộ lọc trung bình và trung vị tại một pixel.
- Giải thích kích thước cửa sổ, cách xử lý biên và đánh đổi giữa khử nhiễu với giữ chi tiết.
- So sánh ngưỡng cố định, Otsu và ngưỡng thích nghi trên cùng một đầu vào.
- Đếm pixel tách sai khi có mặt nạ chuẩn và đọc các vùng lỗi trên hình.

## Ôn nhanh

2 buổi. Buổi 1 so bộ lọc trên ảnh có ảnh sạch đối chiếu. Buổi 2 so các cách đặt ngưỡng trên nền không đều và xem vị trí lỗi.

CV1.1 đã chuyển ảnh sang mức xám và dùng mặt nạ 0/255. Ôn trung bình, trung vị ở bài 1.7.

## Tình huống thực tế

Trên cùng một ảnh, chữ dưới ánh đèn rất rõ, chữ trong bóng lại gần mức sáng của nền. Một vết bụi sáng còn tạo thêm vùng trắng ngoài chữ. Bạn sẽ thử hai bước riêng: khử điểm nhiễu và quyết định pixel nào thuộc vật.

## Trực giác

Bộ lọc cho một pixel hỏi ý kiến hàng xóm. Lấy trung bình giống chia đều ảnh hưởng. Lấy trung vị giống nghe ý kiến ở giữa sau khi xếp hàng. Phân ngưỡng giống chấm đậu hoặc rớt. Có thể dùng một chuẩn cho cả ảnh hoặc lấy chuẩn riêng quanh mỗi điểm.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Kernel | Nhân lọc | Ma trận trọng số 3 × 3 đặt quanh pixel đang tính. |
| Gaussian filter | Lọc Gauss | Lấy trung bình có trọng số lớn hơn gần tâm, làm dịu dao động nhỏ. |
| Median filter | Lọc trung vị | Thay điểm bụi 255 giữa tám pixel 20 bằng 20. |
| Thresholding | Phân ngưỡng | Biến giá trị 140 thành 255 khi ngưỡng là 120. |
| Adaptive threshold | Ngưỡng thích nghi | Chọn ngưỡng riêng tại mỗi vị trí trên tờ giấy bị bóng che. |

### Cửa sổ, trọng số và vùng biên

Cho cửa sổ 3 × 3 có 8 giá trị 20 và một giá trị 245 ở tâm. Lọc trung bình cho `(8 × 20 + 245) / 9 = 45`. Lọc trung vị lấy phần tử thứ 5 trong dãy 9 số đã sắp, được 20. Các số đều tính trên thang cường độ 8 bit. Với nhân Gauss 3 × 3 mẫu có trọng số tâm `4/16` và tổng trọng số còn lại `12/16`, giá trị là `(4 × 245 + 12 × 20) / 16 = 76,25` trước khi làm tròn. Gauss hữu ích với dao động nhẹ trên nhiều pixel. Trung vị hữu ích khi các điểm cực sáng hoặc cực tối rải rác.

Tại góc ảnh, một phần cửa sổ rơi ra ngoài mảng. Đệm biên (border padding) quy định giá trị dùng ở đó, chẳng hạn lặp pixel sát mép hoặc phản chiếu ảnh. Cửa sổ càng lớn càng dễ làm mất nét chữ mảnh. Với `GaussianBlur`, `sigmaX` điều khiển độ trải trọng số theo trục x. Trong bài, `0` yêu cầu OpenCV chọn từ kích thước kernel. `medianBlur` dùng cửa sổ vuông lẻ.

### Ba cách chọn ngưỡng

- **Cố định.** `THRESH_BINARY` cho 255 khi `p > T`, còn lại cho 0. `p` và `T` cùng thang 0–255. Với `T=120`, dãy `[80,120,121]` thành `[0,0,255]`. Với chữ tối trên giấy sáng, `THRESH_BINARY_INV` đảo kết quả để chữ thành tiền cảnh.
- **Otsu.** Thử các ngưỡng toàn ảnh và chọn ngưỡng làm hai nhóm cường độ tách nhau tốt. Có thể hiểu là giảm độ phân tán có trọng số trong hai nhóm. Với `[20,22,200,202]`, tách thành hai cặp chỉ lệch trung bình nhóm 1 đơn vị mỗi điểm. Nếu đưa 200 vào cùng 20 và 22, nhóm đó phân tán hơn hẳn. Khi nền và vật chồng nhau nhiều về mức xám, một ngưỡng toàn ảnh vẫn có thể sai.
- **Thích nghi.** `ADAPTIVE_THRESH_MEAN_C` tính `T(x,y) = m(x,y) − C`. `m` là trung bình các mức xám trong cửa sổ lẻ quanh pixel `(x,y)`. `C` là độ lệch tính bằng mức xám. Nếu `m=100`, `C=-8` thì `T=108`. Pixel 115 thành trắng với `THRESH_BINARY`. Trong bài, `C<0` giúp nền trơn có pixel gần trung bình bị loại. Cửa sổ quá nhỏ có thể tạo lỗ ở vùng vật sáng có nội thất đồng đều.

### Đo thay vì chọn theo cảm giác

Gọi `M` là mặt nạ dự đoán và `G` là mặt nạ chuẩn. Đếm vị trí có `M != G` để biết số pixel tách sai. Ví dụ `M=[0,255,0,255]` và `G=[0,255,255,0]` khác ở 2 trong 4 vị trí. Hãy xem cả bỏ sót vật lẫn nhận nhầm nền vì ảnh rộng có thể chứa nhiều pixel nền.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các hình được tạo từ dữ liệu của bài.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "opencv-python-headless<5" matplotlib scikit-image
```

### Ô 1 – Nạp thư viện

Ô đầu tiên. Chuẩn bị NumPy, OpenCV và Matplotlib.

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
```

### Ô 2 – Tính tay bằng NumPy và kiểm tra bằng OpenCV

Sau Ô 1. Cửa sổ có nhiễu sáng tại tâm. Chỉ so sánh tâm để tránh ảnh hưởng của đệm biên.

```python
patch = np.full((3, 3), 20, dtype=np.uint8)
patch[1, 1] = 245
print("Tự tính:", int(patch.mean()), int(np.median(patch)))
print("OpenCV:", cv.blur(patch, (3, 3))[1, 1],
      cv.medianBlur(patch, 3)[1, 1])
```

```text
Tự tính: 45 20
OpenCV: 45 20
```

### Ô 3 – Tạo tem sáng trên nền sáng dần

Sau Ô 2. Ảnh tự tạo có độ sáng tăng từ trái sang phải. Seed 12 phục vụ lặp lại các điểm nhiễu.

```python
h, w = 100, 160
background = np.tile(np.linspace(35, 150, w, dtype=np.uint8), (h, 1))
truth = np.zeros((h, w), dtype=np.uint8)
truth[35:65, 52:108] = 255
clean = background.copy()
clean[truth > 0] += 55
noisy = clean.copy()
rng = np.random.default_rng(12)
# Lấy vị trí riêng biệt rồi đặt nhiễu cực tối và cực sáng.
points = rng.choice(noisy.size, 200, replace=False)
noisy.flat[points] = np.repeat([0, 255], 100)
median = cv.medianBlur(noisy, 3)
gaussian = cv.GaussianBlur(noisy, (3, 3), 0)
# Tính trên số thực để phép trừ không quay vòng khi âm.
for name, image in [("Nhiễu", noisy), ("Gauss", gaussian),
                    ("Trung vị", median)]:
    error = np.abs(image.astype(float) - clean)
    print(name, round(error.mean(), 2))
```

```text
Nhiễu 1.58
Gauss 1.79
Trung vị 0.03
```

### Ô 4 – So sánh ba ngưỡng sau cùng một bộ lọc

Sau Ô 3. Cả ba dùng median. Đếm lỗi tổng và hai loại lỗi. Kết quả mẫu dùng đúng ảnh tự tạo của bài.

```python
_, fixed = cv.threshold(median, 120, 255, cv.THRESH_BINARY)
# Otsu tự chọn ngưỡng toàn ảnh, nên đối số ngưỡng ban đầu đặt 0.
otsu_t, otsu = cv.threshold(
    median, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU
)
local = cv.adaptiveThreshold(
    median, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 43, -8
)
print("Ngưỡng Otsu:", int(otsu_t))
for name, mask in [("Cố định", fixed), ("Otsu", otsu),
                   ("Thích nghi", local)]:
    missing = np.count_nonzero((truth > 0) & (mask == 0))
    extra = np.count_nonzero((truth == 0) & (mask > 0))
    print(name, "bỏ sót:", missing, "nhận nhầm:", extra)
```

```text
Ngưỡng Otsu: 95
Cố định bỏ sót: 4 nhận nhầm: 4100
Otsu bỏ sót: 2 nhận nhầm: 6812
Thích nghi bỏ sót: 4 nhận nhầm: 0
```

### Ô 5 – Xem lỗi nằm ở đâu

Sau Ô 4. Quan sát nền sáng phía phải và các góc tem đã bị làm tròn sau lọc.

```python
images = [noisy, median, truth, fixed, otsu, local]
titles = ["Đầu vào", "Trung vị", "Mặt nạ chuẩn",
          "Cố định", "Otsu", "Thích nghi"]
fig, axes = plt.subplots(2, 3, figsize=(10, 6))
for ax, image, title in zip(axes.flat, images, titles):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

### Ô 6 – Tách ảnh hưởng của bộ lọc và phép đặt ngưỡng

Sau Ô 5. Chạy Otsu và ngưỡng cục bộ trên cùng hai ảnh đã lọc. Mỗi cấu hình báo số pixel nền bị chọn và số pixel vật bị bỏ sót. Các tham số cục bộ giữ giống Ô 4 để phép so sánh có ý nghĩa.

```python
for filter_name, image in (("Gauss", gaussian), ("Trung vị", median)):
    _, global_mask = cv.threshold(
        image, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU
    )
    local_mask = cv.adaptiveThreshold(
        image, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 43, -8
    )
    for rule, prediction in (("Otsu", global_mask), ("Cục bộ", local_mask)):
        fp = np.count_nonzero((prediction > 0) & (truth == 0))
        fn = np.count_nonzero((prediction == 0) & (truth > 0))
        print(filter_name, rule, fp, fn)
```

Cột số thứ nhất là FP, cột số thứ hai là FN.

```text
Gauss Otsu 6815 6
Gauss Cục bộ 506 50
Trung vị Otsu 6812 2
Trung vị Cục bộ 0 4
```

**Tự kiểm tra.** Chọn hai hàng chỉ khác một yếu tố. Giải thích số lỗi thay đổi nhờ bộ lọc hay nhờ phép đặt ngưỡng. Khi chi phí bỏ sót tem cao, xem riêng FN trước khi quyết định.

## Phân tích kết quả và lỗi

Trong ảnh tự tạo, lọc trung vị hạ sai số cường độ trung bình còn 0,03 mức xám. Bộ lọc Gauss làm mềm ranh giới và lan ảnh hưởng của vài điểm cực trị sang lân cận nên sai số tăng trong phép đo này. So riêng các mặt nạ ở Ô 5. Ngưỡng Otsu bắt gần hết tem nhưng cũng chọn nền sáng ở bên phải. Cửa sổ thích nghi 43 pixel phủ cả vật lẫn vùng nền quanh tem. Với cửa sổ nhỏ hơn, vùng giữa tem có thể bị bỏ sót vì trung bình lân cận đã gần sáng bằng tem.

| Dấu hiệu | Kiểm tra | Cách sửa |
|---|---|---|
| Chữ tối biến thành nền | Đọc pixel giữa nét và nền. | Chọn ngưỡng đảo. |
| Nét mảnh biến mất | So ảnh trước và sau lọc ở cùng tỉ lệ. | Giảm cửa sổ hoặc đổi bộ lọc. |
| Nền một bên bị trắng | So mức xám nền ở hai phía. | Thử ngưỡng cục bộ hoặc cải thiện chiếu sáng. |
| Mặt nạ cục bộ thủng trong vật | Kiểm tra cửa sổ có nằm hoàn toàn trong vật. | Tăng kích thước cửa sổ và xem lại C. |
| Nhận nhầm kết quả cv.threshold | So kiểu của hai biến trả về. | Biến đầu là ngưỡng, biến sau là mặt nạ. |

## Ứng dụng thực tế

- Số hóa tài liệu chọn ngưỡng cục bộ khi trang giấy bị bóng.
- Kiểm tra ngoại quan đo vùng tem sáng sau khi lọc nhiễu điểm.
- Phân tích ảnh hiển vi dùng mặt nạ để đo diện tích vùng nhuộm nếu vật và nền có tương phản đủ lớn.

## Tóm tắt

1. Chọn bộ lọc theo loại nhiễu và kích thước chi tiết.
2. Ngưỡng cố định đơn giản khi điều kiện sáng ổn định.
3. Otsu chọn ngưỡng toàn ảnh từ phân bố giá trị.
4. Ngưỡng thích nghi dùng thông tin lân cận.
5. Tách số pixel bỏ sót và nhận nhầm để chẩn đoán.

```text
Ảnh xám → xem nhiễu → lọc → chọn ngưỡng → mặt nạ
                                  ↓
               soi vật và nền → đo pixel tách sai
```

## Trắc nghiệm

### Nhớ và hiểu

1. Bộ lọc nào lấy giá trị giữa sau khi sắp thứ tự? **A.** Gauss · **B.** Trung bình · **C.** Trung vị · **D.** Otsu
2. Otsu cơ bản trả bao nhiêu ngưỡng cho một ảnh? **A.** 0 · **B.** 1 · **C.** 2 · **D.** Mỗi pixel một ngưỡng
3. Khi nào cần quy tắc đệm biên? **A.** Khi cửa sổ vượt mép ảnh · **B.** Khi mọi pixel sáng · **C.** Khi đổi RGB · **D.** Khi đếm pixel sau ngưỡng
4. Nhân Gauss thông thường đặt trọng số lớn nhất ở đâu? **A.** Góc · **B.** Mép dưới · **C.** Đều ở mọi vị trí · **D.** Tâm

### Vận dụng

5. THRESH_BINARY với T=120, p=120 cho gì? **A.** 120 · **B.** 0 · **C.** 255 · **D.** 1
6. Với m=100 và C=-8, ngưỡng cục bộ là bao nhiêu? **A.** 92 · **B.** 8 · **C.** 108 · **D.** 100
7. Chữ đen trên nền trắng cần mặt nạ chữ trắng. Chọn gì? **A.** RGB2HSV · **B.** THRESH_BINARY · **C.** THRESH_BINARY_INV · **D.** GaussianBlur
8. Cửa sổ có tám giá trị 10 và một giá trị 250. Trung vị là gì? **A.** 10 · **B.** 37 · **C.** 130 · **D.** 250

### Phân tích

9. Phần nền bên phải sáng hơn cả vật bên trái. Cách thử phù hợp nhất? **A.** Một ngưỡng toàn ảnh luôn đúng · **B.** Ngưỡng thích nghi và kiểm tra vùng lỗi · **C.** Chỉ tăng ngưỡng toàn ảnh · **D.** Chỉ đổi kiểu sang float
10. Sau khi tăng cửa sổ lọc, nền sạch nhưng mất nét chữ. Làm gì trước? **A.** Tăng tiếp cửa sổ · **B.** Giảm kích thước lọc và đối chiếu nét · **C.** Đổi ngưỡng sang 0 · **D.** Bỏ ảnh gốc

## Bài tập thực hành

### Bài 1 · Thử đúng điểm bằng ngưỡng

Sau Ô 1. Tạo hàng có pixel 119, 120, 121. So kết quả nhị phân và nhị phân đảo ở ngưỡng 120.

```python
# TODO: Dùng cv.threshold với hai cờ, in cả hai mặt nạ.
```

### Bài 2 · Tách chữ trên ảnh thật

Sau Ô 1. So Otsu đảo và ngưỡng thích nghi đảo trên ảnh page. Chọn hai vùng có độ sáng khác nhau và bình luận nét chữ, nền bị giữ nhầm. Ảnh mẫu chưa có mặt nạ chuẩn nên đánh giá bằng quan sát. [Nguồn ảnh page](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.page)

```python
from skimage import data
page = data.page()
# TODO: Tạo hai mặt nạ đảo và đặt cạnh ảnh gốc.
```

### Bài 3 · Chọn cửa sổ theo lỗi

Sau Ô 4. Thử ít nhất ba kích thước cửa sổ thích nghi. Nộp kết quả bỏ sót, nhận nhầm và giải thích vì sao lựa chọn của bạn phù hợp với kích thước tem.

```python
# TODO: Chạy ba cấu hình và ghi hai loại lỗi cho mỗi cấu hình.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Nhiễu muối tiêu rải rác thử lọc gì? | Trung vị. |
| Kernel lớn ảnh hưởng gì? | Làm mượt mạnh hơn, có thể xóa nét nhỏ. |
| Otsu cho mấy ngưỡng? | Một ngưỡng toàn ảnh. |
| T của ngưỡng thích nghi kiểu mean? | Trung bình lân cận trừ C. |
| p bằng ngưỡng ở THRESH_BINARY? | Đầu ra bằng 0. |

## Đọc thêm và chuẩn bị bài sau

Một mặt nạ đã tách được vật. Làm sao biến nó thành tọa độ để khoanh vật? CV1.3 bắt đầu từ câu hỏi đó. [Phân ngưỡng trong OpenCV](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)

## Đáp án và lời giải

### Trắc nghiệm

1. **C** — Trung vị lấy phần tử giữa. Gauss và trung bình tính tổng có trọng số. Otsu chọn ngưỡng.
2. **B** — Otsu trong bài chọn một điểm chia. A không chia, C sẽ chia thành nhiều nhóm hơn, D mô tả lựa chọn cục bộ.
3. **A** — Bộ lọc cần giá trị ngoài ảnh tại mép. B không liên quan tọa độ, C và D xử lý từng pixel.
4. **D** — Trọng số giảm theo khoảng cách tới tâm. A và B đặt trọng tâm lệch, C là nhân trung bình đều.
5. **B** — Điều kiện là p lớn hơn T. A giữ mức gốc, C là nhánh vượt ngưỡng, D không phải mức đầu ra đã chọn.
6. **C** — 100 trừ số âm bằng 108. A nhầm dấu, B chỉ lấy độ lớn C, D bỏ C.
7. **C** — Ngưỡng đảo đưa cường độ thấp về 255. B giữ phía sáng, A đổi màu, D làm mượt.
8. **A** — Phần tử thứ 5 là 10. B gần trung bình, C là trung điểm hai cực, D là cực đại.
9. **B** — Thích nghi cho ngưỡng theo vùng. A bỏ qua mức sáng chồng lấn, C có thể bỏ sót vật, D giữ nguyên thứ tự.
10. **B** — Cửa sổ nhỏ hơn có thể giữ nét. A làm mờ thêm, C dễ giữ nền, D mất dữ liệu để đối chiếu.

### Bài 1 · Thử đúng điểm bằng ngưỡng

Đầu ra lần lượt là [0, 0, 255] và [255, 255, 0].

```python
samples = np.array([[119, 120, 121]], np.uint8)
for flag in (cv.THRESH_BINARY, cv.THRESH_BINARY_INV):
    _, result = cv.threshold(samples, 120, 255, flag)
    print(result[0].tolist())
```

### Bài 2 · Tách chữ trên ảnh thật

Ảnh bên phải ít bị ảnh hưởng bởi thay đổi sáng chậm. So chi tiết các mảng nền ở cùng vị trí trước khi kết luận.

```python
from skimage import data
page = data.page()
_, global_text = cv.threshold(
    page, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU
)
local_text = cv.adaptiveThreshold(
    page, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 25, 10
)
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, image in zip(axes, [page, global_text, local_text]):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")
plt.show()
```

### Bài 3 · Chọn cửa sổ theo lỗi

Giữ C cố định để chỉ đo tác động của kích thước cửa sổ. Cấu hình ít lỗi tổng nhất là lựa chọn cho mục tiêu coi hai loại lỗi ngang nhau.

```python
for block in (15, 31, 43):
    trial = cv.adaptiveThreshold(
        median, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, block, -8
    )
    missed = np.count_nonzero((truth > 0) & (trial == 0))
    extra = np.count_nonzero((truth == 0) & (trial > 0))
    print(block, missed, extra, missed + extra)
```
