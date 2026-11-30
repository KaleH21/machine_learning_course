# Bài CV1.3 – Phát hiện cạnh và đường bao

> **CV1 · 2 buổi** · Buổi 1 tìm cạnh bằng gradient và Canny. Buổi 2 khoanh, đo và lọc đường bao.

## Sau bài này bạn có thể

- Giải thích vì sao đạo hàm xấp xỉ có thể tìm mép và vì sao cần giữ dấu khi tính Sobel.
- Thử hai ngưỡng Canny và phân tích cạnh đứt hoặc cạnh nhiễu.
- Lấy đường bao ngoài, đọc phân cấp khi vật có lỗ và đo hình học bằng OpenCV.
- Chọn ảnh cạnh hoặc mặt nạ vùng theo câu hỏi cần trả lời.

## Ôn nhanh

2 buổi. Buổi 1 đọc gradient và ảnh cạnh. Buổi 2 lấy hộp từ mặt nạ và chẩn đoán vật dính.

CV1.2 đã tạo mặt nạ 0/255. Ôn ý nghĩa đạo hàm trong bài 1.9 và tọa độ ở CV1.1.

## Tình huống thực tế

Bạn nhận một ảnh có hai linh kiện và một đốm bụi. Hãy đoán hệ thống sẽ thấy bao nhiêu đường nếu linh kiện có lỗ ở giữa. Khi cần đếm linh kiện, mỗi đường nhìn thấy có nên được tính thành một vật?

## Trực giác

Cạnh trả lời “độ sáng thay đổi mạnh ở đâu?”. Đường bao giống nét bút đi quanh một vùng đã chọn. Nó cho ta một dãy tọa độ để đặt hộp, đo hình và xác định lỗ. Một mép sáng có thể là bóng đổ. Một linh kiện có lỗ có thể có cả đường ngoài lẫn đường trong.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Edge | Cạnh | Nơi ánh sáng đổi nhanh, như mép tờ giấy trên nền tối. |
| Gradient | Độ biến thiên có hướng | Hai thành phần cho biết cường độ thay đổi theo trục x và y. |
| Sobel operator | Toán tử Sobel | Dùng cửa sổ lân cận để xấp xỉ gradient theo từng trục. |
| Contour | Đường bao | Chuỗi điểm đi quanh mép vùng tiền cảnh. |
| Hierarchy | Phân cấp đường bao | Ghi quan hệ cha–con, ví dụ đường bao lỗ nằm trong đường bao ngoài. |
| Bounding box | Hộp bao | Hình chữ nhật song song trục bao trọn đường bao. |

### Từ chênh lệch sáng đến ảnh cạnh

Cửa sổ Sobel theo x có các hàng `[-1,0,1]`, `[-2,0,2]`, `[-1,0,1]`. Với ba hàng đều là `[10,10,60]`, độ chênh phải trừ trái là 50 mức. Nhân trọng số theo hàng cho `Gx = (1+2+1) × 50 = 200`. Vì các hàng giống nhau nên `Gy = 0`. `Gx` và `Gy` là đáp ứng theo hai trục, trên thang cường độ đã nhân trọng số. Độ lớn `sqrt(Gx²+Gy²)` bằng 200 trong ví dụ. Nếu sáng giảm theo x, `Gx` âm. Dùng `CV_32F` giữ giá trị âm để chẩn đoán hướng đổi sáng. Gradient hướng về phía cường độ tăng, vuông góc với mép lý tưởng.

Canny nối bốn ý tưởng. Thường làm mượt đầu vào bằng Gaussian trước khi gọi `cv.Canny`. Tiếp theo thuật toán tính gradient, giữ cực đại theo hướng gradient để làm mảnh cạnh, rồi lọc bằng hai ngưỡng. Với ngưỡng thấp 30 và cao 80, đáp ứng 100 là cạnh mạnh, 55 là ứng viên cạnh yếu và 10 bị loại. Bước nối cạnh (hysteresis) giữ ứng viên yếu nếu có đường nối với cạnh mạnh qua các điểm hợp lệ. Ô thực hành dùng `L2gradient=True` để tính độ lớn như công thức trên. Hai ngưỡng áp vào độ mạnh cạnh. Chúng dùng thang đáp ứng gradient, khác với ngưỡng cường độ ở CV1.2.

### Đo vùng từ mặt nạ

`findContours` trong bài dùng ảnh nhị phân một kênh, vùng khác 0 là tiền cảnh. `RETR_EXTERNAL` chỉ lấy biên ngoài. `RETR_TREE` giữ cây lồng nhau, trong đó mỗi bản ghi có chỉ số kế tiếp, trước đó, con đầu tiên và cha. Giá trị -1 biểu thị quan hệ rỗng. `CHAIN_APPROX_SIMPLE` nén điểm thẳng hàng để một đoạn thẳng chỉ cần các đầu mút.

`boundingRect` trả `(x, y, w, h)` theo pixel. Hộp `(10,20,5,4)` chứa cột 10–14, hàng 20–23. Lát cắt NumPy là `[20:24,10:15]`. Với một vùng chữ nhật đặc 5 × 4 pixel, hộp chứa 20 pixel nhưng diện tích đa giác theo tâm các điểm biên là `(5−1) × (4−1) = 12 pixel²`. `cv.contourArea` dùng diện tích đa giác. `cv.countNonZero` đếm số pixel khác 0. `cv.arcLength(c, True)` đo chu vi kín theo pixel.

Dùng Canny để tìm mép khi mức sáng trong vật thay đổi. Dùng mặt nạ đã tách nền nếu muốn đếm vùng đặc và tránh coi hai mép của cùng vệt sáng thành hai vật.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các hình được tạo từ dữ liệu của bài.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "opencv-python-headless<5" matplotlib scikit-image
```

### Ô 1 – Nạp thư viện

Ô đầu tiên. Chuẩn bị thư viện để tạo ảnh và vẽ kết quả.

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
```

### Ô 2 – Kiểm tra dấu Sobel và hai bộ ngưỡng

Sau Ô 1. Dữ liệu tự tạo có mép sáng ở cột 40 và vệt yếu ở cột 75.

```python
step = np.full((60, 110), 30, dtype=np.uint8)
step[:, 40:75] = 190
step[:, 75:] = 203
gx = cv.Sobel(step, cv.CV_32F, 1, 0, ksize=3)
negative = cv.Sobel(step[:, ::-1], cv.CV_32F, 1, 0, ksize=3)
smooth = cv.GaussianBlur(step, (3, 3), 0)
edge_low = cv.Canny(smooth, 10, 25, L2gradient=True)
edge_high = cv.Canny(smooth, 60, 100, L2gradient=True)
print("Đáp ứng hai hướng:", int(gx.max()), int(negative.min()))
print("Số pixel cạnh:", cv.countNonZero(edge_low),
      cv.countNonZero(edge_high))
```

```text
Đáp ứng hai hướng: 640 -640
Số pixel cạnh: 120 60
```

### Ô 3 – Tạo mặt nạ có lỗ, đo và lọc đường bao

Sau Ô 2. Mặt nạ tự tạo có chữ nhật, vòng tròn và đốm bụi. So số đường bao ngoài với cây đầy đủ.

```python
mask = np.zeros((100, 160), dtype=np.uint8)
mask[15:45, 12:50] = 255
cv.circle(mask, (112, 50), 22, 255, -1)
cv.circle(mask, (112, 50), 8, 0, -1)
mask[82:85, 8:11] = 255
outer, _ = cv.findContours(
    mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
)
tree, hierarchy = cv.findContours(
    mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE
)
kept = [c for c in outer if cv.contourArea(c) >= 100]
print("Số đường ngoài, số đường mọi cấp:", len(outer), len(tree))
print("Đường có cha:", np.count_nonzero(hierarchy[0, :, 3] >= 0))
for c in sorted(kept, key=lambda c: cv.boundingRect(c)[0]):
    print(cv.boundingRect(c), round(cv.contourArea(c), 1))
```

```text
Số đường ngoài, số đường mọi cấp: 3 4
Đường có cha: 1
(12, 15, 38, 30) 1073.0
(90, 28, 45, 45) 1454.0
```

### Ô 4 – Đặt cạnh và hộp cùng ảnh nguồn

Sau Ô 3. Cạnh yếu mất ở cặp ngưỡng cao. Hộp giữ lại hai vật dù vòng tròn chứa lỗ.

```python
overlay = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
for c in kept:
    x, y, w, h = cv.boundingRect(c)
    cv.rectangle(overlay, (x, y), (x+w-1, y+h-1), (0, 255, 0), 1)
fig, axes = plt.subplots(2, 3, figsize=(10, 5))
images = [step, edge_low, edge_high, mask,
          cv.cvtColor(overlay, cv.COLOR_BGR2RGB)]
titles = ["Ảnh xám", "Ngưỡng thấp", "Ngưỡng cao", "Mặt nạ", "Hộp"]
for ax, image, title in zip(axes.flat, images, titles):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()
```

### Ô 5 – Kiểm tra hộp và số pixel vùng bên trong

Sau Ô 4. Dùng hai đường bao đã giữ. Đối chiếu diện tích đa giác, tính bằng pixel vuông, với số pixel trắng trong vùng cắt. Dữ liệu mẫu có một vật có lỗ.

```python
for contour in sorted(kept, key=lambda c: cv.boundingRect(c)[0]):
    x, y, width, height = cv.boundingRect(contour)
    region = mask[y:y + height, x:x + width]
    print((x, y, width, height), cv.contourArea(contour),
          cv.countNonZero(region))
```

```text
(12, 15, 38, 30) 1073.0 1140
(90, 28, 45, 45) 1454.0 1320
```

**Tự kiểm tra.** Dùng hình ở Ô 4 để xác nhận hộp chứa đúng vật. Giải thích vì sao số pixel trắng và diện tích đa giác đường bao ngoài có thể khác nhau, kể cả ở vật không có lỗ.

## Phân tích kết quả và lỗi

Ở Ô 2, cặp ngưỡng thấp giữ hai mép chạy qua 60 hàng. Cặp cao chỉ giữ mép mạnh, còn 60 pixel cạnh. Ở Ô 3, cây có bốn đường vì nó chứa thêm biên lỗ. Đếm hai linh kiện bằng đường bao ngoài kết hợp lọc diện tích, rồi dùng ảnh chồng hộp để xác nhận đốm đã bị loại.

| Dấu hiệu | Kiểm tra và cách sửa |
|---|---|
| Mép từ sáng sang tối mất riêng một phía | Kiểm tra kiểu đầu ra Sobel và giá trị âm. Dùng kiểu có dấu hoặc số thực. |
| Canny bắt cả kết cấu nhỏ của nền | Thử làm mượt nhẹ và tăng ngưỡng. Quan sát lại mép yếu cần giữ. |
| Linh kiện có lỗ bị đếm hai lần | Xem cột cha trong hierarchy. Dùng đường bao ngoài khi mỗi vùng ngoài là một vật. |
| Hộp bọc cả nền | Kiểm tra mặt nạ có trắng ở nền hay không. Sửa cực tính trước khi lọc diện tích. |
| Hai vật chỉ ra một hộp | Kiểm tra chúng có dính thành một vùng. Điều chỉnh tạo mặt nạ hoặc xem CV1.4. |

## Ứng dụng thực tế

- Kiểm tra sản xuất lọc linh kiện vỡ bằng chu vi và kích thước hộp.
- Quét tài liệu dùng cạnh để tìm mép trang trước khi chỉnh phối cảnh.
- Đo vật trong ảnh khoa học dùng đường bao từng vùng, sau khi hiệu chuẩn tỉ lệ pixel.

## Tóm tắt

1. Gradient có dấu theo từng trục và có độ lớn.
2. Canny làm mảnh cạnh rồi nối cạnh yếu với cạnh mạnh.
3. Đường bao có thể lồng nhau khi vật có lỗ.
4. Diện tích đa giác và số pixel trắng là hai phép đo khác nhau.

```text
Ảnh xám → Sobel → độ mạnh cạnh → Canny → bản đồ cạnh
Mặt nạ  → findContours → lọc diện tích → hộp và chu vi
```

## Trắc nghiệm

### Nhớ và hiểu

1. Cạnh thường xuất hiện ở đâu? **A.** Cường độ thay đổi mạnh · **B.** Mọi pixel trắng · **C.** Tất cả pixel trung tâm · **D.** Mọi vùng màu đỏ
2. Sobel theo x xấp xỉ đại lượng nào? **A.** Số đường bao · **B.** Biến thiên theo hướng ngang · **C.** Diện tích theo x · **D.** Tần suất mức xám
3. Canny làm gì với cạnh yếu đã qua ngưỡng thấp? **A.** Luôn giữ · **B.** Luôn xóa · **C.** Giữ nếu nối tới cạnh mạnh · **D.** Đặt thành mức xám gốc
4. Chế độ nào chỉ lấy đường bao ngoài? **A.** RETR_TREE · **B.** CHAIN_APPROX_SIMPLE · **C.** RETR_LIST · **D.** RETR_EXTERNAL

### Vận dụng

5. Hộp (10,20,5,4) cắt NumPy thế nào? **A.** `[10:15,20:24]` · **B.** `[20:24,10:15]` · **C.** `[20:23,10:14]` · **D.** `[5:4,10:20]`
6. Sobel cần giữ giá trị âm thì chọn đầu ra nào? **A.** uint8 · **B.** bool · **C.** CV_32F · **D.** Mặt nạ 0/255
7. Mặt nạ có một vòng tròn trắng với lỗ đen. RETR_TREE trả gì? **A.** Một đường ngoài và một đường con · **B.** Hai đường đều cấp ngoài · **C.** Một đường con không cha · **D.** Không có đường bao
8. Muốn loại đốm nhỏ theo diện tích đa giác, dùng gì? **A.** cv.arcLength · **B.** cv.contourArea · **C.** cv.Sobel · **D.** cv.cvtColor

### Phân tích

9. Một linh kiện cho hai mép vì phản sáng. Bước nào giúp đếm vùng? **A.** Đếm mọi thành phần của bản đồ cạnh · **B.** Tạo mặt nạ vùng rồi kiểm tra đường bao ngoài · **C.** Tăng số kênh màu · **D.** Tăng kích thước hiển thị
10. Một vật 5 × 4 pixel cho contourArea=12. Giải thích nào đúng? **A.** OpenCV mất tám pixel · **B.** Hai thước đo dùng cùng định nghĩa · **C.** Diện tích đa giác đi qua tâm pixel biên · **D.** Lỗi do x và y bị đổi

## Bài tập thực hành

### Bài 1 · Đo hộp và chu vi

Sau Ô 3. Sắp hai đường bao được giữ theo x. In chu vi và shape ROI của từng hộp.

```python
# TODO: Sắp, lấy boundingRect, tính arcLength và cắt mask.
```

### Bài 2 · Khoanh đồng xu trên ảnh thật

Sau Ô 1. Dùng ảnh coins. So mặt nạ Otsu và ảnh Canny. Lọc đường bao theo diện tích và ghi lại hai trường hợp khoanh sai hoặc bỏ sót nếu có. [Nguồn ảnh coins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coins)

```python
from skimage import data
coins = data.coins()
# TODO: Làm mượt, tạo ảnh cạnh và mặt nạ, vẽ hộp từ mặt nạ.
```

### Bài 3 · Thử hai vùng dính nhau

Sau Ô 3. Tạo một bản mặt nạ có cầu trắng nối hai vật lớn. Nộp hai mặt nạ, hai số đếm và mô tả điều kiện khiến một đường bao ứng với nhiều vật.

```python
# TODO: Tạo biến thể và chạy lại quy tắc đếm diện tích.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Gradient đo gì? | Độ thay đổi cường độ theo trục. |
| Vì sao Sobel cần giữ dấu? | Để biểu diễn cả hướng tăng và giảm. |
| Canny giữ cạnh yếu khi nào? | Khi cạnh yếu hợp lệ nối tới cạnh mạnh. |
| Muốn lấy biên ngoài? | RETR_EXTERNAL. |
| boundingRect trả về gì? | x, y, chiều rộng, chiều cao. |

## Đọc thêm và chuẩn bị bài sau

Nếu lỗ và đốm làm hỏng mặt nạ trước khi đo, ta có thể chỉnh hình dạng vùng trắng bằng cách nào? CV1.4 sẽ thử phép co và giãn. [Canny](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html) · [Đường bao](https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html)

## Đáp án và lời giải

### Trắc nghiệm

1. **A** — Cạnh cần độ biến thiên. B, C và D chỉ mô tả độ sáng, vị trí hoặc màu.
2. **B** — Nó đo thay đổi theo cột. A, C và D thuộc các phép đo khác.
3. **C** — Nối cạnh quyết định giữ ứng viên. A và B bỏ qua kết nối, D sai vì đầu ra là ảnh cạnh nhị phân.
4. **D** — EXTERNAL lấy biên ngoài. TREE giữ cây, LIST lấy mọi đường không lập cây, SIMPLE là chế độ nén điểm.
5. **B** — Hàng trước, cột sau và cận cuối bị loại. A đảo trục, C hụt hàng cột cuối, D có lát hàng rỗng.
6. **C** — Số thực giữ dấu. A chỉ có số không âm, B và D mất độ lớn và dấu.
7. **A** — Lỗ tạo biên trong nằm dưới biên ngoài. B phủ nhận quan hệ lồng, C thiếu đường cha, D bỏ qua vành trắng.
8. **B** — contourArea đo diện tích. A đo độ dài, C đo gradient, D đổi không gian màu.
9. **B** — Mặt nạ vùng cho đối tượng theo vùng tiền cảnh. A có thể đếm các mép riêng, C và D chưa tách vật.
10. **C** — Khoảng cách tâm biên là 4 và 3. A suy diễn về dữ liệu, B đánh đồng định nghĩa, D không giải thích diện tích.

### Bài 1 · Đo hộp và chu vi

Với ROI, lấy h hàng và w cột bắt đầu tại y và x.

```python
for c in sorted(kept, key=lambda c: cv.boundingRect(c)[0]):
    x, y, w, h = cv.boundingRect(c)
    roi = mask[y:y+h, x:x+w]
    print(round(cv.arcLength(c, True), 1), roi.shape)
```

### Bài 2 · Khoanh đồng xu trên ảnh thật

Đây là cấu hình bắt đầu. So các hộp với ảnh gốc vì nền sáng có thể dính vào xu.

```python
from skimage import data
coins = data.coins()
blur = cv.GaussianBlur(coins, (5, 5), 0)
edges = cv.Canny(blur, 40, 90)
_, binary = cv.threshold(blur, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
contours, _ = cv.findContours(
    binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
)
view = cv.cvtColor(coins, cv.COLOR_GRAY2RGB)
for c in contours:
    if cv.contourArea(c) >= 250:
        x, y, w, h = cv.boundingRect(c)
        cv.rectangle(view, (x, y), (x+w-1, y+h-1), (255, 0, 0), 1)
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, image in zip(axes, (edges, binary, view)):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")
plt.show()
```

### Bài 3 · Thử hai vùng dính nhau

Một cầu nối chạm cả chữ nhật lẫn vòng tròn làm số đường bao đủ lớn giảm từ hai về một.

```python
touching = mask.copy()
cv.line(touching, (48, 32), (96, 38), 255, 3)
contours, _ = cv.findContours(
    touching, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
)
print(len(kept), sum(cv.contourArea(c) >= 100 for c in contours))
```
