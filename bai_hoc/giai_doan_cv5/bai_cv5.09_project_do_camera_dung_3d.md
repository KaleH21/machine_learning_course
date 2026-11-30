# Bài CV5.9 – Project CV-5 · Đo bằng camera hoặc dựng 3D

> **CV5 · 3 buổi** · Buổi 1 chốt yêu cầu và thu mốc. Buổi 2 hiệu chỉnh phép đo. Buổi 3 đối chiếu vật chuẩn và nộp báo cáo.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Hiệu chỉnh phép đo bằng mốc có kích thước đã biết.
- So baseline mm/pixel với homography trên các vật chuẩn giữ riêng.
- Báo sai số có đơn vị, theo tư thế và theo điều kiện ngoài mặt phẳng.
- Chuẩn bị một phương án thử camera thật hoặc một nhánh dựng 3D có đối chiếu.

## Ôn nhanh kiến thức cần có

CV5.1–CV5.2 chiếu và khử méo. CV5.3 đổi hệ phẳng. CV5.5 và CV5.8 cung cấp lựa chọn dựng 3D.

## Mở đầu

Một xưởng muốn đo chiều dài tem trên mặt bàn. Bản đầu dùng một hệ số mm mỗi pixel, tốt khi camera nhìn thẳng nhưng sai khi đổi góc. Bạn cần nộp một phép so đã kiểm bằng thanh chuẩn và chỉ rõ khi nào phép đo nên dừng.

## Trực giác

Một thước đặt ngay trên bàn cho biết độ lớn ở chỗ nó nằm. Nhìn bàn nghiêng, các vạch gần và xa camera không chiếm cùng số pixel. Bốn mốc bao quanh vùng đo giúp đưa cả bàn về mặt phẳng có vị trí và đơn vị rõ ràng.

## Phần 1 – Yêu cầu bàn giao

Nộp notebook chạy từ đầu, ảnh hoặc nguồn dữ liệu, quy ước đơn vị, vị trí mốc và cách ghép 2D–2D, CSV mỗi đoạn đo và báo cáo sai số. Tách mốc hiệu chỉnh khỏi các đầu mút của vật chuẩn. Chốt sai số cho phép trước khi chấm. Với mô phỏng, dùng quy tắc MAE theo mm ≤ 1,5 và sai số tuyệt đối lớn nhất ≤ 3,0 mm trên nhóm **đồng phẳng**. Dùng nhóm ngoài mặt phẳng để tìm giới hạn vận hành. Các ngưỡng này thuộc đề bài mô phỏng.

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Fiducial | Mốc tham chiếu | Điểm có tọa độ biết trước dùng để hiệu chỉnh. | Bốn góc của tấm 180 × 110 mm. |
| Reference object | Vật chuẩn kiểm tra | Vật có kích thước độc lập dùng để chấm. | Thanh 80 mm. |
| Signed error | Sai số có dấu | Số đo trừ kích thước thật. | Đo 78 cho vật 80 mm thì sai số −2 mm. |
| MAE | Sai số tuyệt đối trung bình | Trung bình độ lớn sai số. | Sai số −2 và +1 mm cho MAE 1,5 mm. |
| Out-of-plane | Ngoài mặt phẳng chuẩn | Điểm không thuộc mặt đã dùng fit H. | Thanh được kê cao 14 mm. |

## Phần 2 – Thiết kế đối chứng

Baseline lấy chiều dài cạnh trên 180 mm chia cho khoảng cách pixel của hai mốc cạnh đó, rồi áp hệ số chung cho cả ảnh. Ví dụ cạnh đó dài 360 px thì hệ số là 0,5 mm/px. Thanh dài 200 px được báo 100 mm. Homography dùng cả bốn mốc để đổi từng đầu mút sang mặt phẳng rồi đo Euclid theo CV5.3. Cả hai nhánh nhận cùng tọa độ quan sát. Thử ba tư thế camera và ba kích thước vật chuẩn (50, 80, 120 mm). Mỗi vật có một bản nằm trên bàn và một bản nâng 14 mm. Dùng nhiễu góc Gaussian 0,25 px theo seed 83. Mô phỏng dùng camera lý tưởng, không có méo. Camera thật phải hiệu chuẩn K và méo riêng như CV5.2.

Với H theo hướng pixel sang bàn và $h_{33}=1$, điều kiện $X=(h_{11}u+h_{12}v+h_{13})/(h_{31}u+h_{32}v+1)$ trở thành $[u,v,1,0,0,0,-Xu,-Xv]\,h=X$. $u,v$ là pixel quan sát, $X$ là mm trên bàn, h là tám hệ số của ma trận. Hàng cho Y đổi tương tự và tạo 8 phương trình từ 4 mốc. Ví dụ chỉ có scale 2 mm/px, u=10 và v=0 thì h₁₁=2 và các số hạng khác của hàng này bằng 0, cho X=20 mm. Ô thực hành dùng khử Gauss với chọn pivot trên dữ liệu nhỏ, không dùng phương án này cho mốc gần suy biến. Khi có nhiều mốc thật, dùng fit chuẩn hóa, kiểm tra residual ở mốc giữ lại và tránh đo xa ngoài vùng mốc.

### Phương án camera thật hoặc dựng 3D

Với camera thật, chụp một tập hiệu chuẩn bàn cờ riêng, đo cạnh ô bằng thước rồi chạy CV5.2. Giữ ổn định độ phân giải, focus và zoom. Đặt tấm có bốn mốc và thanh chuẩn độc lập trên bàn. Từ pixel gốc của mốc và đầu mút, dùng cv.undistortPoints với P=K, rồi thay các điểm mô phỏng bằng các điểm đã khử méo. Dùng ít nhất hai góc chụp và nhiều vị trí. Báo tỷ lệ ảnh có thể đo và đối chiếu mm với thước.

Nếu chọn nhánh dựng 3D, dùng stereo đã hiệu chuẩn hoặc RGB-D theo CV5.5 và CV5.8. Ghi thang đo, số điểm hợp lệ và phép đăng ký. Dùng một vài mốc 3D độc lập hoặc cự ly biết trước để báo sai số Euclid và độ phủ. Khi dùng cặp ảnh monocular, cung cấp mốc thang đo trước khi báo mm.

## Phần 3 – Thực hành Colab

### Bước 1 – Mô phỏng mốc và vật chuẩn

Python chuẩn. Tọa độ vật tính theo mm, góc quay nhập theo độ. Mỗi tư thế có cùng bốn mốc cho cả hai phương pháp.

```python
from math import cos, dist, radians, sin
from random import Random

rng = Random(83)
anchors = [(0, 0), (180, 0), (180, 110), (0, 110)]
objects = [(10, 20, 50), (40, 58, 80), (25, 90, 120)]
angles = (8, 25, 42)


def observe(x, y, z, degrees):
    angle = radians(degrees)
    # Quay quanh Y, sau đó tịnh tiến sang hệ camera theo mm.
    camera_x = cos(angle) * x + sin(angle) * z - 90
    camera_y = y - 55
    camera_z = -sin(angle) * x + cos(angle) * z + 450
    u = 700 * camera_x / camera_z + 320
    v = 700 * camera_y / camera_z + 240
    return u + rng.gauss(0, 0.25), v + rng.gauss(0, 0.25)


views = []
for angle in angles:
    corners = [observe(x, y, 0, angle) for x, y in anchors]
    items = [(mode, length, observe(x, y, z, angle),
              observe(x + length, y, z, angle))
             for mode, z in (("phang", 0), ("ke_cao", -14))
             for x, y, length in objects]
    views.append((angle, corners, items))

print(len(views), sum(len(items) for _, _, items in views))
```

```text
3 18
```

### Bước 2 – Tính hệ số và fit homography

Chạy sau bước 1. Khử Gauss trên hệ 8 ẩn. Pivot gần 0 bị từ chối để phát hiện một số trường hợp thiếu ràng buộc. Khi cần độ tin cậy, dùng mốc phủ cả vùng và đo điểm dư.

```python
def solve_linear(rows, rhs):
    n = len(rhs)
    aug = [list(row) + [value] for row, value in zip(rows, rhs, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(aug[i][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        if abs(scale) < 1e-10:
            raise ValueError("Mốc suy biến")
        aug[col] = [v / scale for v in aug[col]]
        for i in range(n):
            if i == col:
                continue
            factor = aug[i][col]
            aug[i] = [a - factor * b for a, b in zip(aug[i], aug[col])]
    return [row[-1] for row in aug]


def fit_plane(pixel_points, plane_points):
    rows, rhs = [], []
    for (u, v), (x, y) in zip(pixel_points, plane_points, strict=True):
        rows.extend(([u, v, 1, 0, 0, 0, -x * u, -x * v],
                     [0, 0, 0, u, v, 1, -y * u, -y * v]))
        rhs.extend((x, y))
    return solve_linear(rows, rhs)


def to_plane(pixel, h):
    u, v = pixel
    w = h[6] * u + h[7] * v + 1
    if abs(w) < 1e-9:
        raise ValueError("Mẫu số phối cảnh quá nhỏ")
    return ((h[0] * u + h[1] * v + h[2]) / w,
            (h[3] * u + h[4] * v + h[5]) / w)


first_corners = views[0][1]
h = fit_plane(first_corners, anchors)
assert max(dist(to_plane(p, h), xy)
           for p, xy in zip(first_corners, anchors)) < 1e-6
print("kiểm tra chiều H đạt")
```

```text
kiểm tra chiều H đạt
```

### Bước 3 – Đo, chấm và lưu từng đoạn

Chạy sau bước 2. Sai số = đo được trừ kích thước chuẩn. Báo riêng từng điều kiện và từng góc trên mặt phẳng.

```python
import csv
from statistics import mean

results = []
for angle, corners, items in views:
    h = fit_plane(corners, anchors)
    mm_per_pixel = dist(anchors[0], anchors[1]) / dist(*corners[:2])
    for mode, reference, a, b in items:
        estimates = {
            "ti_le": dist(a, b) * mm_per_pixel,
            "homography": dist(to_plane(a, h), to_plane(b, h)),
        }
        for method, value in estimates.items():
            results.append(dict(angle_deg=angle, setting=mode, method=method,
                                reference_mm=reference, estimate_mm=value,
                                error_mm=value - reference))


def summarize(records):
    errors = [row["error_mm"] for row in records]
    return (len(errors), mean(abs(e) for e in errors),
            max(map(abs, errors)), mean(errors))


def show(label, records):
    n, mae, maximum, bias = summarize(records)
    print(label, n, f"{mae:.3f}", f"{maximum:.3f}", f"{bias:.3f}")
    return mae <= 1.5 and maximum <= 3


for method in ("ti_le", "homography"):
    data = [row for row in results if row["method"] == method]
    flat = [row for row in data if row["setting"] == "phang"]
    lifted = [row for row in data if row["setting"] == "ke_cao"]
    print(method, "n MAE_mm max_mm bias_mm")
    print("đạt trên mặt phẳng", show("phang", flat))
    show("ke_cao", lifted)
    for angle in angles:
        show(f"{angle} do", [row for row in flat if row["angle_deg"] == angle])

with open("ket_qua_cv5.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
```

Kết quả chạy mô phỏng với seed 83, mỗi điều kiện có 9 đoạn đo cho mỗi phương pháp.

| Phương pháp | MAE đồng phẳng (mm) | Lỗi tối đa đồng phẳng (mm) | MAE kê cao (mm) |
|---|---|---|---|
| Tỉ lệ mm/pixel | 3,561 | 9,297 | 3,349 |
| Homography | 0,212 | 0,445 | 3,263 |

Homography đạt cả hai ngưỡng nghiệm thu trên mặt phẳng. Với nhóm kê cao 14 mm, sai số homography có dấu trung bình +3,263 mm và sai số tuyệt đối lớn nhất 5,949 mm. Phép đo hình chiếu xuống bàn có xu hướng báo dài hơn trong nhóm này.

## Lỗi thường gặp

- Dùng chính kích thước vật chuẩn để fit rồi báo độ chính xác trên vật đó. Giữ mốc hiệu chỉnh và vật kiểm tra riêng.
- Áp một tỷ lệ mm/pixel cho cả ảnh nghiêng. Đo cùng vật ở nhiều hướng và so với H.
- Dùng H với đầu mút ở hai độ cao. Kiểm tra bề mặt đặt vật và gắn cờ ngoài mặt phẳng.

## Ứng dụng thực tế

- Kiểm tra nhãn hoặc bản in trên mặt bàn sản xuất.
- Kiểm tra độ khớp của hai lượt quét mẫu gỗ hoặc đá.

## Tóm tắt

- Chốt dung sai trước khi đo.
- So hai phương pháp trên cùng điểm và vật chuẩn độc lập.
- Báo sai số mm theo góc và công bố giới hạn mặt phẳng.

```text
Mốc mm + pixel → hiệu chỉnh → đo vật giữ riêng → sai số mm
                                         ├→ theo góc và tư thế
                                         └→ đối chiếu giới hạn mặt phẳng
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Mốc hiệu chỉnh cần biết gì?

- A. Tọa độ hoặc kích thước tham chiếu
- B. Seed mô hình
- C. Nhãn chó mèo
- D. Tỉ lệ nén

**Câu 2.** Vật chuẩn dùng ở bước nào?

- A. Fit H rồi tự chấm trên đó
- B. Đối chiếu độc lập
- C. Đặt tiêu đề
- D. Đổi ảnh màu

**Câu 3.** MAE trong project đo với đơn vị gì?

- A. FPS
- B. px²
- C. mm
- D. phần trăm

**Câu 4.** Baseline dùng gì?

- A. Điểm 3D đầy đủ
- B. Méo ống kính
- C. Âm thanh
- D. Tỉ lệ mm/pixel từ cạnh tham chiếu

### Vận dụng

**Câu 5.** Chuẩn 80 mm, đo 78 mm. Sai số có dấu?

- A. −2
- B. 2
- C. 78
- D. 80

**Câu 6.** Hai sai số −2 và +1 mm. MAE?

- A. −0,5
- B. 1,5
- C. 0,5
- D. 3

**Câu 7.** Mốc 180 mm chiếm 360 px. Tỉ lệ?

- A. 2 mm/px
- B. 180 mm/px
- C. 0,5 mm/px
- D. 360 mm/px

**Câu 8.** MAE 1,4 mm, sai số lớn nhất 3,5 mm. Đạt đề bài không?

- A. Đạt vì MAE tốt
- B. Đạt nếu góc nhỏ
- C. Đạt nếu ghi thêm CSV
- D. Không đạt

### Phân tích

**Câu 9.** H khớp bốn mốc đến sai số 0. Điều đó kiểm chứng gì?

- A. Chiều và nội suy ở mốc fit
- B. Độ đúng của mọi thanh chuẩn
- C. Mọi điểm ngoài mặt phẳng
- D. Camera không méo

**Câu 10.** Phép đo tốt trên bàn và sai nhiều khi kê cao. Bước vận hành phù hợp?

- A. Dùng cho mọi vật
- B. Giới hạn mặt phẳng hoặc dùng hình học 3D
- C. Bỏ dữ liệu bàn
- D. Đổi thang hiển thị

## Bài tập thực hành

### Bài 1 – Cơ bản

Thay tọa độ mốc ảnh bằng hình chữ nhật chiếm 360 × 220 px. So chiều dài khi đo đoạn 100 px nằm ngang.

```python
canonical = [(0, 0), (360, 0), (360, 220), (0, 220)]
# TODO: fit H và đo đoạn từ (0,0) tới (100,0)
```

### Bài 2 – Trung bình

Dùng ảnh bàn cờ OpenCV từ CV5.2. Trên các ảnh giữ lại, dùng bốn mốc ngoài để hiệu chỉnh, rồi đo một đoạn lưới bên trong. Báo sai số theo cạnh ô. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/left01.jpg)

```python
indices = [0, 8, 53, 45]
# TODO: chạy sau hiệu chuẩn CV5.2, dùng góc khử méo và đo đoạn giữ lại
```

### Bài 3 – Thử thách

Thực hiện hồ sơ nghiệm thu với dữ liệu camera thật hoặc dựng 3D trên dữ liệu đã hiệu chuẩn. Tiêu chí gồm chuẩn độc lập, đơn vị, độ phủ, sai số theo nhóm và một ca vi phạm giả thiết.

```python
experiments = []
# TODO: khai báo mốc, so cấu hình và xuất báo cáo theo từng mẫu
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Vai trò của mốc hiệu chỉnh? | Đặt phép biến đổi về hệ có đơn vị. |
| Vật chuẩn có nên tham gia fit không? | Giữ riêng để chấm. |
| MAE của dự án dùng đơn vị gì? | mm. |
| Nhóm kê cao dùng để làm gì? | Thử giới hạn của phép đo phẳng. |
| Tệp CSV cần gì? | Góc, điều kiện, phương pháp, chuẩn, đo và sai số. |

## Đọc thêm và câu hỏi chuyển bài

Sau khi hiểu tọa độ và hình học nhiều góc nhìn, mô hình thị giác nền tảng học biểu diễn ảnh bằng cách nào? [Lộ trình CV6](../../lo_trinh.md#cv6).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Mốc cần hình học biết trước. B, C, D không cấp đơn vị đo.
2. **B**. Vật chuẩn kiểm tra đo. A gây tự chấm, C và D không liên quan.
3. **C**. Số đo và chuẩn đều mm. A là tốc độ, B là sai số bình phương pixel, D là tỷ lệ.
4. **D**. Baseline dùng một hệ số. A và B thuộc mô hình khác, C không có.
5. **A**. 78−80=−2. B là trị tuyệt đối, C và D là chiều dài.
6. **B**. (2+1)/2=1,5. A là bias, C lấy trị tuyệt đối bias, D chưa chia.
7. **C**. 180/360=0,5. A nghịch đảo, B và D lấy độ dài thô.
8. **D**. Cả hai điều kiện phải đồng thời đúng. A, B, C bỏ ngưỡng tối đa.
9. **A**. Bốn mốc dùng để fit, chỉ là kiểm tra hợp đồng. B, C, D đòi kiểm chứng khác.
10. **B**. Giới hạn hoặc đổi mô hình giải quyết nguyên nhân. A vượt miền, C bỏ ca hợp lệ, D không sửa hình học.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Cạnh 180 mm tương ứng 360 px nên đoạn 100 px là 50 mm.

```python
mat = fit_plane(canonical, anchors)
assert abs(dist(to_plane((0, 0), mat), to_plane((100, 0), mat)) - 50) < 1e-9
```

#### Bài 2 – Trung bình

Khử méo các góc bằng K đã fit. Bốn điểm chuẩn theo ô là (0,0), (8,0), (8,5), (0,5). Đo đoạn cột 2 đến 6 trên hàng 2. Vì chưa biết cạnh ô theo mm, sai số chỉ được báo theo cạnh ô.

```python
for name, _, corners in holdout:
    ideal = cv.undistortPoints(corners, k, distortion, P=k)[:, 0]
    corners_xy = [tuple(map(float, ideal[i])) for i in indices]
    h = fit_plane(corners_xy, [(0, 0), (8, 0), (8, 5), (0, 5)])
    p, q = [to_plane(tuple(map(float, ideal[i])), h) for i in (20, 24)]
    print(name, "sai số theo ô", round(dist(p, q) - 4, 4))
```

#### Bài 3 – Thử thách

Với đo phẳng, lưu ít nhất một ảnh kê cao để minh họa giới hạn, dùng thước đo ba kích thước và so ở nhiều góc. Với dựng 3D, chọn mốc chuẩn có khoảng cách đã biết. Báo số mốc dựng được trên tổng số mốc và sai số Euclid của các cặp giữ.
