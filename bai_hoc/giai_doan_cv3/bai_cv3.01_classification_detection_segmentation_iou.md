# Bài CV3.1 – Classification, Detection, Segmentation và IoU

> **CV3 · 1 buổi** · Chọn đầu ra đúng và đo độ khớp vị trí của hộp.

## Sau bài này bạn có thể

- Phân biệt phân loại ảnh, phát hiện vật thể và phân đoạn theo đầu ra.
- Đổi hộp giữa góc trái–phải, tâm–kích thước và tọa độ chuẩn hóa.
- Tính tay IoU khi hộp chồng, chạm, nằm trong nhau hoặc tách rời.
- Dùng hình và số để kiểm tra hộp sai tọa độ trên ảnh thật.

## Ôn nhanh

CV2.6 trả một nhãn cho một ảnh. CV1.1 dùng tọa độ `(x,y)` và chỉ mục `[y,x]`. CV1.3 đã dùng hộp bao `(x,y,w,h)`.

## Tình huống thực tế

Một khay có ba đồng xu. Máy phân loại ảnh có thể nói “có xu”. Để gắp từng đồng, robot cần biết vị trí từng đồng. Để đo phần bề mặt bị che, ta cần biết các pixel thuộc vùng nhìn thấy của từng đồng.

## Trực giác

Cùng nhìn một ảnh, người thứ nhất chọn tên, người thứ hai khoanh chữ nhật, người thứ ba tô sát mép. Khi so hai chữ nhật, hãy tưởng tượng đặt hai tờ giấy lên nhau. Số đo cần tính phần chung tương đối với phần hai tờ giấy phủ.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Đầu ra hoặc ví dụ |
|---|---|---|
| Image classification | Phân loại ảnh | Một nhãn hoặc vài nhãn cho cả ảnh, ví dụ có đồng xu. |
| Object detection | Phát hiện vật thể | Một danh sách hộp, nhãn và điểm cho từng xu. |
| Semantic segmentation | Phân đoạn ngữ nghĩa | Mỗi pixel có nhãn như xu hoặc nền. Hai đồng cùng lớp được tô cùng nhãn. |
| Instance segmentation | Phân đoạn từng vật thể | Mỗi đồng có mặt nạ riêng, dù cùng là xu. |
| Bounding box | Hộp bao | Hình chữ nhật khoanh vật, thường chứa cả một ít nền. |
| Ground truth | Nhãn chuẩn | Hộp và nhãn được gán theo quy ước dùng để chấm. |

### Ba cách biểu diễn hộp

- `xyxy=(x1,y1,x2,y2)` dùng hai góc. Trong bài, biên phải và dưới là cận ngoài. Hộp nguyên `(10,20,30,35)` cắt ảnh bằng `image[20:35,10:30]`.
- `xywh` theo kiểu `cv.boundingRect` ở CV1.3 dùng góc trái trên và kích thước. Cùng hộp trên là `(10,20,20,15)`, rộng 20 và cao 15 pixel.
- `cxcywh` dùng tâm và kích thước. Cùng hộp trên là `(20,27.5,20,15)`. Nếu ảnh rộng 100, cao 50 thì bản chuẩn hóa là `(0.20,0.55,0.20,0.30)`. Chia `cx,w` cho rộng và `cy,h` cho cao. Các số chuẩn hóa không có đơn vị.

Tâm là trung bình hai tọa độ biên tương ứng. Từ tâm và kích thước, trừ hoặc cộng nửa chiều để lấy góc. Giữ số thực khi tính IoU. Khi cần cắt ảnh, làm tròn ra ngoài và chặn vào khung. Đọc quy ước API trước khi dùng `xywh` vì có thư viện dùng tên này cho 4 số bắt đầu bằng tâm.

### IoU đo giao trên hợp

**Intersection over Union** (IoU, tỉ lệ giao trên hợp) là `I/U`, với `I` là diện tích chung và `U=A+B−I`. `A,B` là diện tích hai hộp. Các diện tích tính bằng pixel² nếu tọa độ theo pixel. IoU không có đơn vị và nằm từ 0 đến 1. Rộng giao bằng `max(0,min(x2a,x2b)−max(x1a,x1b))`. Cao giao dùng công thức tương tự theo y. Nhân hai chiều cho diện tích giao.

Ví dụ `A=(0,0,4,4)` và `B=(2,0,6,4)`. Hai hộp có diện tích 16 mỗi hộp. Giao rộng 2, cao 4 nên `I=8`. Hợp là `16+16−8=24`. IoU là `8/24≈0,333`. Nếu chỉ chạm biên, rộng hoặc cao giao bằng 0. Nếu một hộp 2 × 2 nằm gọn trong hộp 4 × 4, IoU bằng `4/16=0,25`. Với hai hộp diện tích dương trùng khít, IoU bằng 1. Hộp đảo góc hoặc rộng 0 cần được sửa hoặc loại khi chuẩn bị dữ liệu.

Một điểm confidence (điểm tin cậy) của mô hình dùng để xếp hạng dự đoán. IoU cần hai hộp cụ thể và đo phần trùng vị trí. Dự đoán có điểm cao vẫn có thể đặt hộp lệch.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Mỗi ô ghi rõ dữ liệu và bước cần chạy trước.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install numpy matplotlib scikit-image
```

### Ô 1 – Nạp thư viện

Ô đầu tiên. Chuẩn bị dữ liệu ảnh và công cụ vẽ hộp.

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from skimage import data
```

### Ô 2 – Đổi giữa góc và tâm chuẩn hóa

Sau Ô 1. Sử dụng hộp tính tay trên ảnh rộng 100, cao 50.

```python
def to_normalized(box, width, height):
    x1, y1, x2, y2 = box
    return ((x1+x2)/(2*width), (y1+y2)/(2*height),
            (x2-x1)/width, (y2-y1)/height)

def from_normalized(box, width, height):
    cx, cy, w, h = box
    return ((cx-w/2)*width, (cy-h/2)*height,
            (cx+w/2)*width, (cy+h/2)*height)

box = (10, 20, 30, 35)
norm = to_normalized(box, 100, 50)
print(norm)
restored = from_normalized(norm, 100, 50)
np.testing.assert_allclose(restored, box)
```

```text
(0.2, 0.55, 0.2, 0.3)
```

### Ô 3 – Tự tính IoU và kiểm tra các biên

Sau Ô 1. Các hộp tự tạo có cùng hệ tọa độ. Hàm cho 0 khi hợp bằng 0.

```python
def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2-x1) * max(0, y2-y1)

def iou(a, b):
    shared = (max(a[0], b[0]), max(a[1], b[1]),
              min(a[2], b[2]), min(a[3], b[3]))
    intersection = area(shared)
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0

a = (0, 0, 4, 4)
for b in [(2, 0, 6, 4), (4, 0, 8, 4), (1, 1, 3, 3), a]:
    print(f"IoU = {iou(a, b):.3f}")
```

```text
IoU = 0.333
IoU = 0.000
IoU = 0.250
IoU = 1.000
```

### Ô 4 – Vẽ hai hộp trên ảnh thật

Sau Ô 3. Dùng ảnh tiền xu của scikit-image và một hộp tham chiếu vẽ tay quanh đồng ở hàng đầu. Hộp cam là ví dụ tự đặt lệch, dùng để kiểm tra hình học. [Nguồn ảnh coins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coins)

```python
coins = data.coins()
reference = (20, 13, 66, 61)
proposal = (30, 17, 73, 62)

def draw_box(ax, box, color, name):
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                           edgecolor=color, linewidth=2, label=name))

fig, ax = plt.subplots(figsize=(8, 5))
ax.imshow(coins, cmap="gray", vmin=0, vmax=255)
draw_box(ax, reference, "lime", "Tham chiếu")
draw_box(ax, proposal, "orange", "Ứng viên")
ax.legend()
ax.set(xlabel="x (pixel)", ylabel="y (pixel)")
plt.show()
print(f"IoU hai hộp: {iou(reference, proposal):.3f}")
```

```text
IoU hai hộp: 0.619
```

## Phân tích kết quả và lỗi

Trên ảnh tiền xu, hộp cam đạt IoU 0,619 dù các cạnh bị dịch. Với ngưỡng 0,50, cặp này đạt điều kiện vị trí. Với ngưỡng 0,75, nó chưa đạt. Một hộp cần khớp đến mức nào còn phụ thuộc mục tiêu sử dụng.

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Hộp trượt theo trục chéo | Tách x là cột, y là hàng. Kiểm tra riêng rộng và cao. |
| Cùng hình nhưng IoU gần 0 | So cả hai hộp trên cùng ảnh và cùng quy ước pixel hoặc chuẩn hóa. |
| Hộp có rộng hay cao âm | Kiểm tra thứ tự hai góc trước khi chấm. |
| Chọn phân loại cho nhiệm vụ khoanh từng vật | Xác định đầu ra cần danh sách hộp hay mặt nạ từng vật. |

## Ứng dụng thực tế

- Phân loại ảnh kho hàng theo nhóm sản phẩm.
- Khoanh từng kiện trên băng chuyền để xác định vị trí lấy kiện.
- Tính diện tích vùng hư hỏng trên mặt hàng bằng phân đoạn.

## Tóm tắt

1. Phân loại gán nhãn ảnh, detection khoanh vật, segmentation gán nhãn pixel.
2. Đổi hộp đúng quy ước và cùng hệ tọa độ.
3. IoU bằng giao chia hợp, 0 khi rời và 1 khi khớp.

```text
Yêu cầu → nhãn ảnh / hộp + nhãn / mặt nạ
Hộp dự đoán + hộp chuẩn → giao và hợp → IoU
```

## Trắc nghiệm

### Nhớ và hiểu

1. Muốn biết có bao nhiêu và ở đâu, chọn tác vụ gì? **A.** Detection · **B.** Chỉ classification · **C.** Đổi màu · **D.** Chỉ chuẩn hóa
2. Semantic segmentation trả gì? **A.** Một điểm mỗi ảnh · **B.** Một hộp toàn ảnh · **C.** Nhãn theo pixel · **D.** FPS
3. IoU là gì? **A.** Giao chia hợp · **B.** Hợp chia giao · **C.** Tổng diện tích · **D.** Confidence
4. xyxy chứa gì? **A.** Tâm và rộng cao · **B.** Hai góc · **C.** Nhãn và điểm · **D.** Kích thước ảnh

### Vận dụng

5. Hộp (10,20,30,35) có rộng cao nào? **A.** 30,35 · **B.** 20,15 · **C.** 15,20 · **D.** 40,55
6. Hai hộp diện tích 16 và 16, giao 8. IoU gần bao nhiêu? **A.** 0,25 · **B.** 0,333 · **C.** 0,5 · **D.** 1
7. Ảnh W=100, H=50. Tâm (20,10) chuẩn hóa thành gì? **A.** (0,2;0,2) · **B.** (0,4;0,1) · **C.** (20;10) · **D.** (0,2;0,1)
8. Hai hộp chỉ chạm cạnh. IoU là bao nhiêu? **A.** 0 · **B.** 0,5 · **C.** 1 · **D.** 2

### Phân tích

9. Hộp dự đoán có confidence 0,95. Kết luận nào chắc chắn? **A.** IoU bằng 0,95 · **B.** Vị trí hoàn hảo · **C.** Điểm xếp hạng cao, cần nhãn chuẩn để đo IoU · **D.** Ảnh không có vật khác
10. Cần mặt nạ riêng cho hai xu chạm nhau. Chọn gì? **A.** Phân loại ảnh · **B.** Phân đoạn ngữ nghĩa theo một lớp xu · **C.** Phân đoạn từng vật thể · **D.** Hộp toàn ảnh

## Bài tập thực hành

### Bài 1 · Hộp nằm trong hộp

Sau Ô 3. Tính IoU của hộp 2 × 2 bên trong hộp 6 × 6, rồi đổi thứ tự đối số.

```python
# TODO: Tạo hai hộp và xác nhận IoU đối xứng.
```

### Bài 2 · Cắt một xu từ ảnh thật

Sau Ô 4. Lấy hộp tham chiếu, đổi qua tâm chuẩn hóa và đổi lại. Cắt ảnh và kiểm tra shape.

```python
# TODO: Dùng W, H từ coins.shape rồi cắt bằng [y1:y2, x1:x2].
```

### Bài 3 · Đo tác động của độ lệch

Sau Ô 3. Dịch một hộp cố định qua ít nhất bốn độ lệch theo x. Báo IoU và suy ra vùng độ lệch nào còn đạt 0,5.

```python
# TODO: Giữ nguyên kích thước và tính IoU khi thay lần lượt x1, x2.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Detection trả gì? | Hộp, nhãn và điểm cho từng dự đoán. |
| Instance segmentation trả gì? | Mặt nạ cho từng vật. |
| Chiều x theo trục nào? | Cột. |
| IoU của hai hộp trùng? | 1 nếu diện tích dương. |
| Có nên trộn pixel và chuẩn hóa? | Đưa về cùng hệ trước khi so. |

## Đọc thêm và chuẩn bị bài sau

Nếu một xu có ba hộp chồng nhau, ta giữ hộp nào? CV3.2 trả lời bằng NMS và nối sang cách chấm detector. [Chuẩn đánh giá COCO](https://cocodataset.org/#detection-eval)

## Đáp án và lời giải

### Trắc nghiệm

1. **A** — A trả hộp từng vật. B thiếu vị trí, C và D xử lý biểu diễn.
2. **C** — C mô tả đầu ra theo pixel. A và B thiếu độ chi tiết, D đo nhịp video.
3. **A** — A chia phần trùng cho vùng phủ chung. B đảo, C thiếu phần chung, D là điểm mô hình.
4. **B** — B đúng quy ước góc. A là cxcywh, C và D là thông tin khác.
5. **B** — Lấy góc cuối trừ đầu trên từng trục. A lấy tọa độ cuối, C đảo, D cộng.
6. **B** — 8/(16+16−8)=1/3. A chia cho tổng, C chia cho một hộp, D đòi trùng.
7. **A** — Chia x cho 100, y cho 50. B đảo mẫu số, C chưa chia, D chia cả hai cho rộng.
8. **A** — Diện tích giao bằng 0. B và C cần vùng trùng, D vượt miền giá trị.
9. **C** — Điểm và IoU đo hai việc. A và B suy ra vị trí thiếu căn cứ, D bỏ qua các vật khác.
10. **C** — C trả mặt nạ theo từng đồng. A và D thiếu pixel, B gộp đồng theo lớp.

### Bài 1 · Hộp nằm trong hộp

Diện tích giao 4, diện tích hợp 36, nên IoU bằng 1/9.

```python
inner, outer = (2, 2, 4, 4), (0, 0, 6, 6)
assert np.isclose(iou(inner, outer), 1/9)
assert iou(inner, outer) == iou(outer, inner)
```

### Bài 2 · Cắt một xu từ ảnh thật

Làm tròn về tọa độ nguyên vì đầu vào bài này ban đầu là số nguyên.

```python
h, w = coins.shape
restored = from_normalized(to_normalized(reference, w, h), w, h)
x1, y1, x2, y2 = map(round, restored)
crop = coins[y1:y2, x1:x2]
print(crop.shape)
plt.imshow(crop, cmap="gray")
plt.show()
```

### Bài 3 · Đo tác động của độ lệch

Với hộp vuông cạnh 30, dịch 10 pixel cho IoU đúng 0,5.

```python
fixed = (0, 0, 30, 30)
for dx in (0, 5, 10, 15, 30):
    score = iou(fixed, (dx, 0, dx+30, 30))
    print(dx, round(score, 3), score >= 0.5)
```
