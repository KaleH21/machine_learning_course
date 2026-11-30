# Bài CV7.1 – OCR và đọc biển số

> **CV7 · 2 buổi** · Buổi 1 phát hiện và chỉnh vùng chữ. Buổi 2 đọc ký tự, chấm CER và xem lỗi.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Nối vùng chữ, chỉnh phối cảnh và đọc chuỗi.
- Tính CER bằng phép thêm, xóa, thay ký tự.
- Tách lỗi phát hiện vùng khỏi lỗi đọc và báo tỷ lệ đúng cả biển.

## Ôn nhanh kiến thức cần có

CV1.2 dùng ngưỡng, CV1.3 đọc contour, CV1.11 và CV5.3 dùng homography. CV3.1 dùng IoU cho hộp.

## Mở đầu

Một máy đọc mã trên thẻ ra vào trả 297108 thay vì 297106. Sai một ký tự có thể làm tra nhầm bản ghi. Một ảnh khác bị nghiêng đến mức vùng chữ chưa được tìm thấy. Hai lỗi cần thống kê riêng.

## Trực giác

Đọc một tấm biển giống nhấc tấm thẻ nghiêng lên để nhìn thẳng rồi đọc từ trái sang phải. Nếu thẻ bị bỏ qua hoặc bị cắt mất góc, người đọc giỏi đến đâu cũng thiếu ký tự.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Optical Character Recognition | Nhận dạng ký tự quang học | Biến chữ trong ảnh thành chuỗi. | Đọc mã trên thẻ in. |
| Text detection | Phát hiện vùng chữ | Tìm hộp, đa giác hoặc mặt nạ chứa chữ. | Tứ giác nghiêng bao tấm biển. |
| Rectification | Chỉnh phối cảnh | Đưa tứ giác về hình chữ nhật. | Góc biển trở về bốn góc của ảnh cắt. |
| Edit distance | Khoảng cách chỉnh sửa | Số phép thêm, xóa hoặc thay ít nhất. | 106 thành 108 cần một phép thay. |
| Character Error Rate | Tỷ lệ lỗi ký tự | Tổng số phép sửa chia tổng độ dài chuỗi chuẩn. | Sai một ký tự trong 6 cho 1/6. |

### Pipeline và giao thức chấm

Phát hiện tứ giác và sắp góc trái trên, phải trên, phải dưới, trái dưới. Dùng homography đưa vùng biển về lưới chuẩn, đọc ký tự và xử lý định dạng. Trong bài, ảnh mô phỏng chỉ có một vùng biển sáng. Tách chữ số theo thành phần liên thông rồi so từng nét với mẫu cố định. Với chữ dính nhau hoặc biển hai hàng, cần bộ đọc chuỗi phù hợp và quy tắc thứ tự đã định. Chỉnh phối cảnh không khôi phục nét đã mất do mờ hoặc thiếu pixel. [OpenCV Geometric Image Transformations](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html) · [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)

Với chuỗi chuẩn dài N, $CER=(S+D+I)/N$. S, D, I lần lượt là số phép thay, xóa, thêm trong một căn chỉnh tối thiểu. N và tử số tính bằng ký tự, tỷ lệ không có đơn vị. Mã 297106 thành 297108 có CER 1/6 ≈ 0,167 nhưng độ đúng cả biển bằng 0. Gộp CER bằng tổng lỗi chia tổng ký tự. Độ đúng cả biển là số chuỗi đúng hoàn toàn chia số biển. Nếu bỏ sót biển, dự đoán là chuỗi rỗng khi chấm hệ thống đầu cuối. CER có thể vượt 1 nếu chèn nhiều ký tự. Chốt cách chuẩn hóa khoảng trắng, dấu phân cách và kiểu chữ trước khi chấm. Bài chỉ dùng chuỗi ASCII sáu chữ số.

## Thực hành Colab

### Ô 1 – Tự tính CER

Python chuẩn, dùng các chuỗi mô phỏng. Hàng động lưu chi phí của tiền tố chuỗi chuẩn và dự đoán.

```python
def edit_distance(truth, guess):
    previous = list(range(len(guess) + 1))
    for i, expected in enumerate(truth, 1):
        current = [i]
        for j, found in enumerate(guess, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (expected != found)))
        previous = current
    return previous[-1]


def ocr_scores(rows):
    edits = sum(edit_distance(a, b) for a, b in rows)
    chars = sum(len(a) for a, _ in rows)
    return edits / chars, sum(a == b for a, b in rows) / len(rows)


print(ocr_scores([("297106", "297108"), ("800251", "")]))
```

```text
(0.5833333333333334, 0.0)
```

### Ô 2 – Tạo khung nghiêng và tìm vùng biển

Dùng NumPy và OpenCV trên Colab. Dữ liệu hoàn toàn mô phỏng, không ngẫu nhiên. Tiền cảnh trắng rõ trên nền tối.

```python
import cv2 as cv
import numpy as np

width, height = 190, 58
dest = np.float32([[0, 0], [width - 1, 0],
                   [width - 1, height - 1], [0, height - 1]])
quad = np.float32([[52, 30], [238, 47], [227, 104], [30, 90]])
font = cv.FONT_HERSHEY_SIMPLEX


def plate_scene(code):
    plate = np.full((height, width), 245, np.uint8)
    for i, ch in enumerate(code):
        cv.putText(plate, ch, (10 + 28 * i, 42), font, 1, 15, 2)
    matrix = cv.getPerspectiveTransform(dest, quad)
    return cv.warpPerspective(plate, matrix, (280, 140), borderValue=25)


def rectify(scene):
    contours, _ = cv.findContours((scene > 120).astype(np.uint8),
                                  cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv.contourArea)
    polygon = cv.approxPolyDP(contour, 0.02 * cv.arcLength(contour, True), True)
    if len(polygon) != 4:
        return None
    points = polygon.reshape(-1, 2).astype(np.float32)
    diagonal = points.sum(1)
    other = points[:, 1] - points[:, 0]
    order = [diagonal.argmin(), other.argmin(),
             diagonal.argmax(), other.argmax()]
    if len(set(order)) != 4:
        return None
    matrix = cv.getPerspectiveTransform(points[order], dest)
    return cv.warpPerspective(scene, matrix, (width, height), borderValue=245)


print(rectify(plate_scene("297106")).shape)
```

```text
(58, 190)
```

### Ô 3 – Đọc chữ số và chấm đầu cuối

Chạy sau ô 1–2. Mẫu được sinh từ phông OpenCV đã biết. Bỏ biên của crop để không đọc đường viền như ký tự.

```python
def glyphs(image):
    ink = (image < 120).astype(np.uint8)
    ink[:4] = ink[-4:] = 0
    ink[:, :4] = ink[:, -4:] = 0
    _, _, stats, _ = cv.connectedComponentsWithStats(ink)
    boxes = sorted((x, y, w, h) for x, y, w, h, area in stats[1:]
                   if h >= 14 and area >= 20)
    return [cv.resize(ink[y:y+h, x:x+w].astype(np.float32), (14, 22),
                      interpolation=cv.INTER_AREA)
            for x, y, w, h in boxes]


templates = {}
for digit in "0123456789":
    image = np.full((height, width), 245, np.uint8)
    cv.putText(image, digit, (10, 42), font, 1, 15, 2)
    templates[digit] = glyphs(image)[0]


def read_plate(scene):
    flat = rectify(scene)
    if flat is None:
        return ""
    return "".join(min(templates, key=lambda ch: np.mean((g-templates[ch])**2))
                   for g in glyphs(flat))


rows = [(code, read_plate(plate_scene(code)))
        for code in ("297106", "800251", "700112")]
rows.append(("326491", read_plate(np.full((140, 280), 25, np.uint8))))
print(rows)
print(tuple(round(v, 3) for v in ocr_scores(rows)))
```

```text
[('297106', '297106'), ('800251', '800251'), ('700112', '700112'), ('326491', '')]
(0.25, 0.75)
```

Ba biển nhìn thấy được đọc đúng. Ở ca cuối, vùng biển vắng trong ảnh mô phỏng nên hệ thống trả chuỗi rỗng. CER đầu cuối là 6/24 và độ đúng cả biển là 3/4.

## Lỗi thường gặp

- Bỏ ca không tìm thấy biển khỏi CER. Chấm đầu cuối với chuỗi rỗng và báo thêm số phát hiện được.
- Sắp sai thứ tự góc khiến ảnh bị lật. Vẽ số thứ tự góc lên ảnh và thử với một chuỗi bất đối xứng.
- Dùng mẫu ký tự cố định cho mọi kiểu in. Đo trên nhiều nguồn ảnh, độ mờ và chiều cao chữ.

## Ứng dụng thực tế

- Đọc mã linh kiện hoặc số lô trên dây chuyền.
- Số hóa nhãn tài liệu và chuyển các chuỗi không chắc chắn cho người kiểm tra.

## Tóm tắt

- Pipeline có vùng, chỉnh phối cảnh và bộ đọc.
- CER đếm lỗi ký tự, exact match chấm toàn chuỗi.
- Chấm đầu cuối cần tính cả biển bị bỏ sót.

```text
Ảnh → vùng chữ → homography → đọc chuỗi → CER và đúng cả biển
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** OCR đầu ra gì?

- A. Chuỗi ký tự
- B. FPS
- C. Độ sâu
- D. Tọa độ 3D

**Câu 2.** Rectification làm gì?

- A. Tăng seed
- B. Đưa tứ giác về lưới chuẩn
- C. Chấm CER
- D. Chọn người dùng

**Câu 3.** Edit distance dùng phép nào?

- A. Chỉ cộng pixel
- B. Chỉ xóa
- C. Thêm, xóa, thay
- D. Chỉ đổi kích thước

**Câu 4.** Exact match chấm điều gì?

- A. Số contour
- B. Số frame
- C. Độ sáng
- D. Toàn chuỗi đúng

### Vận dụng

**Câu 5.** Chuẩn 106, đọc 108. Số phép sửa?

- A. 1
- B. 2
- C. 3
- D. 0

**Câu 6.** Chuỗi đúng 6 ký tự, đọc rỗng. CER riêng?

- A. 0
- B. 1
- C. 6
- D. 1/6

**Câu 7.** Một biển 6 ký tự có một lỗi, exact match bao nhiêu?

- A. 5/6
- B. 1/6
- C. 0
- D. 1

**Câu 8.** Hai chuỗi chuẩn dài 3 và 6, tổng lỗi 3. CER gộp?

- A. 3
- B. 1/2
- C. 1
- D. 1/3

### Phân tích

**Câu 9.** Cùng biển mờ, đọc đúng nếu cho crop chuẩn. Kiểm tra bước nào?

- A. Phát hiện/cắt vùng
- B. Chỉ seed
- C. Đơn vị mm
- D. Ngôn ngữ hệ thống

**Câu 10.** CER có thể lớn hơn 1 khi nào?

- A. Chuỗi lúc nào cũng bằng chuẩn
- B. Nhiều ký tự chèn
- C. File PNG
- D. Chỉ đổi kiểu chữ đã chuẩn hóa

## Bài tập thực hành

### Bài 1 – Cơ bản

Tính khoảng cách từ 1234 tới 124. Cho biết loại sửa.

```python
truth, predicted = "1234", "124"
# TODO: gọi edit_distance và xác định phép sửa
```

### Bài 2 – Trung bình

Chọn các ảnh chữ thật trong TextOCR. Giữ nguyên split, trích các vùng nhãn chữ số và ghi CER với bộ đọc chuỗi phù hợp. [TextOCR](https://textvqa.org/textocr/)

```python
rows = []
# TODO: đọc chú thích, cắt vùng và lưu cặp chuỗi
```

### Bài 3 – Thử thách

Tạo bộ biển mô phỏng hoặc ảnh thẻ do bạn sở hữu với nhiều mức méo và hai loại font. Tiêu chí gồm tỉ lệ tìm vùng, CER, đúng cả chuỗi và ca lỗi.

```python
scenarios = []
# TODO: xác định nhóm và đo các bước trên cùng ảnh
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| OCR trả gì? | Chuỗi. |
| Rectification dùng gì cho tứ giác? | Homography. |
| CER mẫu số là gì? | Số ký tự chuẩn. |
| Đọc rỗng khi bỏ sót có được tính không? | Có khi chấm đầu cuối. |
| Exact match chấp nhận sai một ký tự không? | Chỉ nhận chuỗi đúng hoàn toàn. |

## Đọc thêm và câu hỏi chuyển bài

Khi đầu ra là so hai ảnh cùng người, cách chọn ngưỡng và chấm lỗi thay đổi ra sao? [Xác minh và nhận diện khuôn mặt](bai_cv7.02_xac_minh_nhan_dien_khuon_mat.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. OCR đọc chữ. B, C và D đo đại lượng khác.
2. **B**. Biến đổi phối cảnh trước đọc. A, C, D ở bước khác.
3. **C**. Ba phép tạo căn chỉnh. A và D khác dạng dữ liệu, B thiếu phép.
4. **D**. Cả chuỗi phải khớp. A, B, C không đo ký tự.
5. **A**. Đổi 6 thành 8. B và C thừa, D bỏ lỗi.
6. **B**. Sáu phép xóa chia sáu. A bỏ lỗi, C chưa chia, D đếm một lỗi.
7. **C**. Sai một ký tự làm toàn chuỗi sai. A và B là tỷ lệ ký tự, D chỉ khi khớp.
8. **D**. 3/(3+6)=1/3. A chưa chia, B và C sai mẫu.
9. **A**. Crop chuẩn cô lập bước đọc. B, C, D chưa giải thích chênh.
10. **B**. Tử số có thể vượt N. A, C và D không làm tăng số lỗi theo quy tắc đã chốt.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Xóa ký tự 3. CER riêng là 1/4.

```python
assert edit_distance(truth, predicted) == 1
```

#### Bài 2 – Trung bình

Giữ quy tắc lọc chuỗi chỉ gồm chữ số. Chấm bộ đọc trên crop chuẩn trước, sau đó đo đầu cuối nếu có detector. Báo số crop hợp lệ, chuỗi rỗng và trường hợp ảnh quá nhỏ.

#### Bài 3 – Thử thách

Giữ chuỗi và split theo ảnh gốc. Đánh dấu sai do phát hiện, do cắt và do đọc bằng cách chạy lại cùng ảnh với crop chuẩn. Kiểm tra ảnh trống cũng như biển hợp lệ.
