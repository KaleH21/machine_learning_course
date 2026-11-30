# Bài CV5.4 – Hình học hai góc nhìn

> **CV5 · 2 buổi** · Buổi 1 dựng đường epipolar và đọc F, E. Buổi 2 ghép đặc trưng và lọc cặp sai.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Tìm đường epipolar của điểm từ ảnh thứ nhất trong ảnh thứ hai.
- Phân biệt Fundamental Matrix và Essential Matrix.
- Fit F bằng RANSAC và kiểm tra inlier bằng sai số hình học.

## Ôn nhanh kiến thức cần có

CV1.10–CV1.11 giới thiệu ghép đặc trưng, RANSAC và SVD. CV5.1 đọc hệ camera và K. CV5.3 phân biệt chiếu 3D và ánh xạ phẳng.

## Mở đầu

Một ảnh cho thấy hai cửa sổ giống nhau. Khi camera dịch sang cạnh, bộ ghép đặc trưng nối nhầm cửa sổ. Tọa độ trong hai ảnh có thể giúp bỏ nhiều cặp sai trước khi đưa vào bài toán 3D.

## Trực giác

Một pixel cho biết tia từ camera thứ nhất. Nhìn tia đó từ camera thứ hai, các điểm khả dĩ nằm dọc một đường trên ảnh thứ hai. Cặp ghép xa đường ấy rất khó thuộc cùng một điểm 3D.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Epipolar plane | Mặt phẳng đối cực | Chứa hai tâm camera và một điểm 3D. | Cắt ảnh thứ hai thành một đường. |
| Epipolar line | Đường đối cực | Đường cần chứa điểm khớp ở ảnh kia. | Sau chỉnh ảnh có thể là hàng v = 8. |
| Fundamental Matrix | Ma trận cơ bản | Nối pixel đồng nhất với đường đối cực ở ảnh kia. | F biến p₁ thành đường ℓ₂. |
| Essential Matrix | Ma trận thiết yếu | Ràng buộc các tia chuẩn hóa bởi K. | E biểu thị R và hướng t. |
| Inlier | Cặp phù hợp | Cặp nằm trong ngưỡng sai số của mô hình. | Điểm cách đường 0,5 pixel với ngưỡng 1 pixel. |

### Từ tia sang đường

Với $p_i=(u_i,v_i,1)^T$ theo lưới ảnh lý tưởng, đường $\ell_2=Fp_1=(a,b,c)^T$ có phương trình $au+bv+c=0$. Số $p_2^TFp_1$ bằng 0 trong trường hợp lý tưởng. F có kích thước 3 × 3, hạng 2 với hai tâm phân biệt. Nhân toàn bộ F với một hằng khác 0 giữ nguyên đường. Vì hệ số đường có thang tự do, dùng khoảng cách $|au+bv+c|/\sqrt{a^2+b^2}$ để đọc sai số theo pixel ở ảnh 2. Ví dụ đường (0,2,−16) tương ứng v=8. Điểm (12,9) cách đường $|18-16|/2=1$ pixel. Nếu a,b cùng bằng 0, bỏ phép chấm điểm–đường này.

Với $q_i=K_i^{-1}p_i$ là tia không đơn vị đã khử méo, $q_2^TEq_1=0$. Nếu $P_2=RP_1+t$ thì $E=[t]_\times R$, trong đó $[t]_\times v=t\times v$. $F=K_2^{-T}E K_1^{-1}$. Độ lớn t chưa xác định từ cặp ảnh monocular. Ví dụ R = I và t chỉ theo hướng ngang, với hai K giống nhau, đường chuẩn hóa và ảnh lý tưởng đều nằm ngang. Pose từ E có nhiều nghiệm đại số. Dùng độ sâu dương ở cả hai ảnh để chọn nghiệm phù hợp. [OpenCV Fundamental và Essential Matrix](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

### Fit F khi có outlier

Thuật toán 8 điểm lập mỗi cặp thành một ràng buộc tuyến tính. Chuẩn hóa điểm bằng dời tâm và đổi scale trước khi fit giúp điều kiện số tốt hơn. SVD tách ma trận thành các hướng và giá trị suy biến. Vectơ ứng với giá trị suy biến nhỏ nhất của hệ ràng buộc cho nghiệm xấp xỉ trong bài toán đủ hạng. Đặt giá trị suy biến nhỏ nhất của F thành 0 để buộc hạng 2 rồi đưa về lưới pixel gốc. Trong thực hành dùng RANSAC để đề xuất mô hình từ nhiều mẫu, chấm inlier và giảm tác động của cặp sai. Kiểm tra thêm độ phủ ảnh và hình học cảnh. Camera chỉ quay hoặc cảnh gần phẳng có thể cho mô hình thiếu ràng buộc để dựng sâu.

## Thực hành Colab

### Ô 1 – Tính khoảng cách tới đường đối cực

Python chuẩn. Hai ảnh giả lập đã chỉnh và F tỉ lệ theo quy ước để đường ảnh 2 có v bằng ảnh 1.

```python
from math import hypot


def epipolar_line(f, p):
    return tuple(sum(a * b for a, b in zip(row, (*p, 1))) for row in f)


def line_distance(line, point):
    a, b, c = line
    norm = hypot(a, b)
    return abs(a * point[0] + b * point[1] + c) / norm if norm else None


f = ((0, 0, 0), (0, 0, 2), (0, -2, 0))
line = epipolar_line(f, (30, 8))
print(line, [line_distance(line, p) for p in ((12, 8), (12, 9), (12, 16))])
```

```text
(0, 2, -16) [0.0, 1.0, 8.0]
```

### Ô 2 – Tạo cặp đúng xen cặp sai

Cần NumPy và OpenCV. Hai camera giả lập có dịch và quay, với 50 điểm độ sâu khác nhau. Seed 29 tạo nhiễu 0,2 px. Thêm 12 cặp sai cách xa hàng thường thấy.

```python
import cv2 as cv
import numpy as np

rng = np.random.default_rng(29)
xyz = rng.uniform([-1, -0.7, 3], [1, 0.7, 8], (50, 3))
k = np.float64([[700, 0, 320], [0, 700, 240], [0, 0, 1]])
zero = np.zeros(3)
a, _ = cv.projectPoints(xyz, zero, zero, k, None)
b, _ = cv.projectPoints(xyz, np.array([0., 0.08, 0.]),
                        np.array([-0.5, 0., 0.]), k, None)
p1 = a[:, 0] + rng.normal(0, 0.2, (50, 2))
p2 = b[:, 0] + rng.normal(0, 0.2, (50, 2))
p2[-12:, 1] += 30
print(p1.shape, p2.shape)
```

```text
(50, 2) (50, 2)
```

### Ô 3 – Lọc với F và chấm inlier

Chạy ô 1–2 trước. Mốc đo là pixel. RANSAC có thể chấp nhận một số cặp sai gần đường. Số inlier cụ thể có thể đổi theo phiên bản OpenCV.

```python
cv.setRNGSeed(29)
f, mask = cv.findFundamentalMat(p1, p2, cv.FM_RANSAC, 1.0, 0.999, 5000)
if f is None or f.shape != (3, 3) or mask is None:
    raise ValueError("Không ước lượng được một F hợp lệ")
kept = mask.ravel().astype(bool)
errors = [line_distance(epipolar_line(f, p), q)
          for p, q in zip(p1[kept], p2[kept])]
if not errors:
    raise ValueError("Không có inlier")
print("inlier trên 38 cặp đúng", int(kept[:-12].sum()))
print("inlier trên 12 cặp sai", int(kept[-12:].sum()))
print("trung vị cách đường (px)", round(float(np.median(errors)), 3))
```

```text
inlier trên 38 cặp đúng 35
inlier trên 12 cặp sai 0
trung vị cách đường (px) 0.241
```

Kết quả mẫu dùng OpenCV 4.12. Trong lần chạy này, mô hình loại hết 12 cặp sai và bỏ thêm 3 cặp đúng. Việc siết ngưỡng có thể giảm thêm số cặp đúng được giữ.

## Lỗi thường gặp

- Dùng E trực tiếp với pixel chưa chuẩn hóa. Khử méo, chuyển qua K nghịch đảo hoặc dùng giao diện nhận K.
- Dùng trị tuyệt đối p₂ᵀFp₁ làm khoảng cách pixel. Chia cho độ dài pháp tuyến của đường.
- Chọn mô hình chỉ bằng số inlier. Kiểm tra cặp trên toàn ảnh, cảnh phẳng và thị sai nhỏ.

## Ứng dụng thực tế

- Lọc ghép đặc trưng cho phần mềm dựng 3D công trình.
- Giảm tìm kiếm khi so hai ảnh kiểm tra băng tải.

## Tóm tắt

- F nối pixel với đường, E nối các tia chuẩn hóa.
- Dùng RANSAC khi có cặp sai và kiểm tra độ phủ.
- Cặp đúng gần đường nhưng điều kiện này vẫn có thể giữ nhầm.

```text
p₁ → F → đường ℓ₂ → khoảng cách của p₂
q₁, q₂ đã chuẩn hóa → E → ứng viên R và hướng t
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** F p₁ là gì?

- A. Pixel duy nhất
- B. Đường trong ảnh thứ hai
- C. Tâm camera
- D. Độ sâu

**Câu 2.** E dùng loại điểm nào?

- A. Tia chuẩn hóa
- B. Màu RGB
- C. Hộp ảnh
- D. Tọa độ theo mét của vật

**Câu 3.** Hạng F lý tưởng khi hai tâm phân biệt?

- A. 1
- B. 3
- C. 2
- D. 4

**Câu 4.** RANSAC dùng để xử lý gì?

- A. Chọn màu
- B. Chỉnh gamma
- C. Sửa seed
- D. Cặp sai

### Vận dụng

**Câu 5.** Đường y=8, điểm (12,9) cách bao xa?

- A. 0
- B. 1 px
- C. 4 px
- D. 9 px

**Câu 6.** Nhân F với 5 ảnh hưởng gì tới đường hình học?

- A. Dời sang phải
- B. Xoay 5 độ
- C. Giữ nguyên
- D. Tạo độ sâu

**Câu 7.** Nếu a=0, b=2, c=−16 và v=8, tích đại số bằng bao nhiêu?

- A. 0
- B. 8
- C. 16
- D. 32

**Câu 8.** Cặp cách đường 8 px, ngưỡng kiểm tra 1 px. Xử lý?

- A. Giữ vì 8 dương
- B. Đổi K ngay
- C. Tăng điểm descriptor
- D. Loại theo kiểm tra hình học

### Phân tích

**Câu 9.** Một cặp sai tình cờ cùng hàng. Kiểm tra khoảng cách có thể làm gì?

- A. Giữ nhầm
- B. Luôn loại
- C. Cho độ sâu chuẩn
- D. Tìm đúng ID chắc chắn

**Câu 10.** Camera chỉ quay quanh tâm. Điều gì khó xác định?

- A. Kích thước ảnh
- B. Độ sâu từ thị sai
- C. Màu nền
- D. Tên hai file

## Bài tập thực hành

### Bài 1 – Cơ bản

Đổi line thành (0,4,−32). So khoảng cách của ba điểm ở ô 1.

```python
scaled = (0, 4, -32)
# TODO: kiểm tra ba khoảng cách có đổi hay không
```

### Bài 2 – Trung bình

Tải aloeL.jpg và aloeR.jpg từ bộ mẫu OpenCV. Hai ảnh thật đã chỉnh ngang. Ghép đặc trưng SIFT và so số cặp trước/sau lọc |v₁−v₂| ≤ 2 px. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

```python
paths = ("aloeL.jpg", "aloeR.jpg")
# TODO: lấy SIFT, ghép kNN và kiểm tra chênh lệch y
```

### Bài 3 – Thử thách

Tạo bộ cặp với nhiều điểm lặp dọc cùng hàng. So một bộ lọc epipolar với một phương pháp bổ sung. Tiêu chí gồm số cặp sai còn giữ và ít nhất một trường hợp nhầm.

```python
rules = ("epipolar", "phối hợp")
# TODO: đếm TP và FP của từng cấu hình trên cùng cặp
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| F làm gì? | Pixel ảnh 1 thành đường ảnh 2. |
| E cần gì trước khi dùng? | Tia chuẩn hóa và khử méo. |
| Hạng F lý tưởng? | 2 với baseline khác 0. |
| RANSAC trả thêm gì? | Mặt nạ cặp phù hợp. |
| Cùng đường khẳng định đúng cặp không? | Cần thêm bằng chứng ghép. |

## Đọc thêm và câu hỏi chuyển bài

Khi đường đối cực đã nằm ngang, lấy chênh lệch cột để đo độ sâu như thế nào? [Stereo và độ sâu](bai_cv5.05_stereo_va_do_sau.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **B**. F xác định đường. A đòi ghép, C và D là đại lượng 3D.
2. **A**. E dùng điểm đã chuyển qua K nghịch đảo. Các lựa chọn khác không phải đầu vào đó.
3. **C**. Hai không gian epipolar cho hạng 2. A thiếu hạng, B bỏ tính suy biến, D vượt kích thước.
4. **D**. RANSAC tìm mô hình đồng thuận. A, B, C không phải mục tiêu hình học.
5. **B**. Hiệu theo trục y là 1. A ở đúng đường, C lấy nhầm trục, D là tọa độ.
6. **C**. Phương trình đường giữ nghiệm khi nhân chung. A, B, D không xảy ra.
7. **A**. 2×8−16=0. B là tọa độ, C thiếu trừ, D cộng sai dấu.
8. **D**. Sai lệch vượt ngưỡng. A, B, C không giải quyết điều kiện đã đặt.
9. **A**. Cùng hàng chỉ là điều kiện cần. B, C, D đòi bằng chứng thêm.
10. **B**. Hai tâm trùng làm mất baseline. Các mục khác vẫn đọc được.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Cả tử số và mẫu số nhân 2. Khoảng cách vẫn là 0, 1, 8 px.

```python
assert [line_distance(scaled, p) for p in ((12,8),(12,9),(12,16))] == [0,1,8]
```

#### Bài 2 – Trung bình

Sau kiểm tra tỷ số khoảng cách descriptor, lấy tọa độ ứng viên. Chấm chênh theo y ở cùng lưới độ phân giải và báo số giữ.

```python
images = [cv.imread(p, cv.IMREAD_GRAYSCALE) for p in paths]
if any(im is None for im in images):
    raise FileNotFoundError(paths)
sift = cv.SIFT_create(nfeatures=1500)
(k1, d1), (k2, d2) = [sift.detectAndCompute(im, None) for im in images]
pairs = cv.BFMatcher().knnMatch(d1, d2, k=2)
pairs = [p[0] for p in pairs
         if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
kept = [m for m in pairs if abs(k1[m.queryIdx].pt[1]
                               - k2[m.trainIdx].pt[1]) <= 2]
print(len(pairs), len(kept))
```

#### Bài 3 – Thử thách

Có thể yêu cầu ghép descriptor hai chiều nhất quán. Tạo một cặp lặp có tọa độ y bằng nhau nhưng độ tương đồng không đối xứng. So TP/FP trước và sau.
