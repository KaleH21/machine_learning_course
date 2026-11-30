# Bài CV5.5 – Stereo và độ sâu

> **CV5 · 2 buổi** · Buổi 1 chỉnh cặp ảnh và đo disparity. Buổi 2 tái tạo độ sâu, kiểm tra che khuất và đánh giá stereo.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Giải thích vai trò của stereo rectification.
- Tính độ sâu và điểm camera từ disparity.
- Tìm vùng ghép mơ hồ hoặc không có khớp và báo độ phủ.

## Ôn nhanh kiến thức cần có

CV5.1 đọc K. CV5.2 hiệu chuẩn. CV5.4 dựng đường đối cực. CV1.5 dùng remap và phép biến đổi hình học.

## Mở đầu

Hãy nhìn hai ngón tay ở hai khoảng cách và lần lượt nhắm từng mắt. Ngón gần dường như dịch nhiều hơn. Camera stereo dùng lượng dịch tương tự để phân biệt vật gần, vật xa và vùng một camera không nhìn thấy.

## Trực giác

Hai camera đứng cách nhau như hai người quan sát. Người thứ hai thấy vật lệch sang một bên. Với vật xa, hai hướng gần song song. Vì dịch nhỏ, một sai lệch rất nhỏ khi chọn pixel cũng đủ làm độ sâu thay đổi nhiều.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Stereo rectification | Chỉnh thẳng cặp stereo | Biến đổi hai ảnh để điểm khớp nằm trên cùng hàng. | Sau chỉnh tìm cột bên phải trên hàng y. |
| Baseline | Khoảng cách hai camera | Độ dài giữa hai tâm camera. | 0,12 m. |
| Disparity | Thị sai theo pixel | Hiệu cột trái và cột phải sau chỉnh. | 60 trừ 50 được 10 px. |
| Triangulation | Tam giác hóa | Suy ra điểm 3D từ hai hoặc nhiều tia từ các tâm khác nhau. | Dựng tọa độ của mốc thấy từ hai camera. |
| Occlusion | Che khuất | Điểm chỉ nhìn thấy từ một phía. | Mép thùng che nền trong ảnh phải. |

### Chỉnh, ghép và kiểm tra

Khi đã biết K, méo và ngoại tham số giữa hai camera, cv.stereoRectify tạo phép quay chỉnh R₁, R₂, hai ma trận chiếu P₁, P₂ và ma trận Q để đổi disparity sang 3D. Dùng cv.initUndistortRectifyMap với K và méo gốc cùng Rᵢ,Pᵢ để tạo bản đồ, rồi cv.remap ảnh. Kiểm tra chênh y của một số cặp điểm và chỉ dùng ROI hợp lệ. Trên ảnh đã chỉnh, block matching so nhiều cửa sổ theo hàng. Nếu hai ứng viên có điểm gần nhau, coi kết quả mơ hồ. Nếu tìm ngược từ phải sang trái không về điểm đầu, bỏ hoặc gắn cờ. SGBM tổng hợp chi phí qua nhiều đường để khuyến khích disparity lân cận nhất quán. [OpenCV Stereo Rectify và StereoSGBM](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

### Độ sâu từ hình học hai tia

Giả sử ảnh đã chỉnh ngang, cùng tiêu cự f theo px, tâm phải lệch baseline B theo +X. Đặt $d=u_L-u_R$ theo px và $\Delta c=c_{x,R}-c_{x,L}$. Khi đó $Z=fB/(d+\Delta c)$, có cùng đơn vị với B. Ví dụ f = 600 px, B = 0,12 m, d = 24 px và hai điểm chính cùng x thì Z = 72/24 = 3 m. Nếu d = 23 px thì Z ≈ 3,13 m. Nếu d = 3 px thì Z = 24 m, còn d = 2 px sẽ báo 36 m. Tránh dùng disparity đánh dấu không hợp lệ hay mẫu số không dương trong quy ước này. Nếu lấy được Z, tia camera trái cho $X=(u_L-c_x)Z/f_x$, $Y=(v_L-c_y)Z/f_y$. Với pixel trái (380,240), tâm (320,240), fₓ=fᵧ=600 và Z=3 m, điểm là (0,3;0;3) m. Với phép chỉnh tổng quát, dùng P₁,P₂ hoặc Q sinh ra từ cùng cấu hình thay vì đoán dấu.

## Thực hành Colab

### Ô 1 – Tìm disparity trên một hàng giá trị

Python chuẩn. Hàng bên phải là bản dịch 2 vị trí của hàng trái, với hai pixel mới cuối hàng. Cửa sổ ba pixel. Từ chối ứng viên tốt nhất nếu đồng hạng hoặc không qua kiểm tra khớp ngược.

```python
def patch_match(src, dst, x, offsets, radius=1):
    if not radius <= x < len(src) - radius:
        return None
    scores = []
    for offset in offsets:
        y = x + offset
        if radius <= y < len(dst) - radius:
            sad = sum(abs(src[x + j] - dst[y + j])
                      for j in range(-radius, radius + 1))
            scores.append((sad, y))
    scores.sort()
    if len(scores) < 2 or scores[0][0] == scores[1][0]:
        return None
    return scores[0][1]


def consistent_disparity(left, right, x, limit):
    target = patch_match(left, right, x, range(-limit, 1))
    if target is None:
        return None
    back = patch_match(right, left, target, range(limit + 1))
    return x - target if back == x else None


left = [0, 2, 9, 1, 6, 3, 8, 4, 7]
right = left[2:] + [5, 10]
print(consistent_disparity(left, right, 5, 4))
print(consistent_disparity([5] * 9, [5] * 9, 5, 4))
```

```text
2
None
```

### Ô 2 – Dựng tọa độ 3D từ disparity hợp lệ

Chạy độc lập. Các tham số mô phỏng lấy theo ví dụ tính tay. Với quy ước này, chỉ dùng mẫu số dương.

```python
def stereo_point(u, v, disparity, k, baseline, dcx=0):
    fx, fy, cx, cy = k
    if disparity is None or disparity + dcx <= 0:
        return None
    z = fx * baseline / (disparity + dcx)
    return (u - cx) * z / fx, (v - cy) * z / fy, z


k = (600, 600, 320, 240)
for d in (24, 23, None):
    p = stereo_point(380, 240, d, k, 0.12)
    print(None if p is None else tuple(round(v, 3) for v in p))
```

```text
(0.3, 0.0, 3.0)
(0.313, 0.0, 3.13)
None
```

### Ô 3 – Chỉnh hai camera và kiểm tra bằng tam giác hóa

Cần NumPy và OpenCV. Hai camera mô phỏng, camera phải xoay nhẹ quanh Z, baseline khoảng 0,12 m. Chỉnh các điểm 2D trực tiếp, rồi dùng hai ma trận chiếu mới để tam giác hóa. Nếu xử lý ảnh, dùng cùng R, P để tạo bản đồ remap.

```python
import cv2 as cv
import numpy as np

camera_matrix = np.float64([[600, 0, 320], [0, 600, 240], [0, 0, 1]])
d = np.zeros(5)
size = (640, 480)
rvec, t = np.array([0., 0., 0.06]), np.array([-0.12, 0., 0.])
rotation, _ = cv.Rodrigues(rvec)
world = np.array([[0.3, 0.1, 3.], [0.1, -0.2, 2.], [-0.2, 0.2, 4.]])
zero = np.zeros(3)
left, _ = cv.projectPoints(world, zero, zero, camera_matrix, d)
right, _ = cv.projectPoints(world, rvec, t, camera_matrix, d)
r1, r2, p1, p2, _, _, _ = cv.stereoRectify(
    camera_matrix, d, camera_matrix, d, size, rotation, t
)

xy_left = cv.undistortPoints(left, camera_matrix, d, R=r1, P=p1)[:, 0]
xy_right = cv.undistortPoints(right, camera_matrix, d, R=r2, P=p2)[:, 0]
homogeneous = cv.triangulatePoints(p1, p2, xy_left.T, xy_right.T)
reconstructed = (homogeneous[:3] / homogeneous[3]).T
# Tam giác hóa trả điểm trong hệ camera trái đã chỉnh.
truth_rectified = world @ r1.T
max_before = np.max(np.abs(left[:, 0, 1] - right[:, 0, 1]))
max_after = np.max(np.abs(xy_left[:, 1] - xy_right[:, 1]))
print(f"chênh y gốc lớn nhất {max_before:.3f} px")
print("chênh y sau chỉnh < 0,001 px", max_after < 0.001)
print("tọa độ 3D đúng", np.allclose(reconstructed, truth_rectified))
```

```text
chênh y gốc lớn nhất 3.562 px
chênh y sau chỉnh < 0,001 px True
tọa độ 3D đúng True
```

### Ô 4 – Tạo disparity dày đặc trên ảnh đã chỉnh

Dùng cặp Aloe đã chỉnh ngang, tải aloeL.jpg và aloeR.jpg từ thư mục mẫu OpenCV hoặc đặt hai tệp sẵn trong Colab. Tìm d trong khoảng 0 đến 127 pixel. Kết quả là disparity cùng mask của matcher. [Ảnh Aloe và mã mẫu OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/python/stereo_match.py) · [Nguồn Middlebury 2006](https://vision.middlebury.edu/stereo/data/scenes2006/)

```python
from pathlib import Path
from urllib.request import urlretrieve

import cv2 as cv

base = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
names = ("aloeL.jpg", "aloeR.jpg")
for name in names:
    if not Path(name).is_file():
        urlretrieve(base + name, name)
a, b = [cv.imread(path, cv.IMREAD_GRAYSCALE)
        for path in names]
if a is None or b is None or a.shape != b.shape:
    raise ValueError("Cần cặp ảnh xám cùng kích thước")
min_d = 0
model = cv.StereoSGBM_create(
    minDisparity=min_d, numDisparities=128, blockSize=5,
    P1=8 * 5 ** 2, P2=32 * 5 ** 2,
    disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=50,
    speckleRange=2,
)
disparity = model.compute(a, b).astype("float32") / 16
valid = disparity > min_d - 1
print(disparity.shape, round(float(valid.mean()), 3))
```

```text
(1110, 1282) 0.793
```

## Lỗi thường gặp

- Trộn baseline mm với kết quả mong đợi m. Ghi rõ B và đầu ra dùng cùng đơn vị.
- Dùng giá trị disparity SGBM nguyên mà quên chia 16. Kiểm tra định dạng trước khi đổi độ sâu.
- Ép vùng bị che thành độ sâu 0. Giữ mask hợp lệ để tránh làm sai thống kê.

## Ứng dụng thực tế

- Ước lượng khoảng cách tới kiện hàng khi robot di chuyển trong kho.
- Đo mặt cắt tương đối của địa hình từ cặp ảnh.

## Tóm tắt

- Chỉnh ảnh để tìm khớp trên cùng hàng.
- Biết baseline và độ dịch để xác định độ sâu.
- Báo độ phủ cùng sai số, giữ vùng không khớp riêng.

```text
K, méo, R,t → rectification → ghép theo hàng → disparity + mask → 3D
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Sau chỉnh ngang, tìm khớp trên hướng chính nào?

- A. Hàng cùng y
- B. Cột cùng x
- C. Đường tròn
- D. Trục màu

**Câu 2.** Baseline là gì?

- A. Tiêu cự
- B. Khoảng cách giữa hai tâm
- C. Độ cao vật
- D. Độ rộng ảnh

**Câu 3.** Disparity bài quy ước thế nào?

- A. u_R−u_L
- B. v_L−v_R
- C. u_L−u_R
- D. v_L+v_R

**Câu 4.** Occlusion nghĩa là gì?

- A. Hai ảnh giống hẳn
- B. Đổi màu tự động
- C. Chia ảnh làm đôi
- D. Điểm bị che trong một ảnh

### Vận dụng

**Câu 5.** f=600 px, B=0,12 m, d=24 px, Δc=0. Z?

- A. 3 m
- B. 0,3 m
- C. 24 m
- D. 72 m

**Câu 6.** u_L=60, u_R=50. Disparity?

- A. −10
- B. 10
- C. 110
- D. 1,2

**Câu 7.** Đầu ra cố định của matcher là 384, hệ số 16. Disparity?

- A. 6144
- B. 384
- C. 24
- D. 16

**Câu 8.** Q của stereoRectify dùng để làm gì?

- A. Chọn cặp descriptor
- B. Tìm góc bàn cờ
- C. Xoay lại ảnh JPEG
- D. Đổi disparity sang điểm 3D

### Phân tích

**Câu 9.** Nền phẳng cùng màu cho nhiều cửa sổ bằng điểm. Cần xử lý?

- A. Gắn cờ mơ hồ
- B. Chọn độ sâu gần nhất chắc chắn
- C. Coi mọi cặp đúng
- D. Tăng baseline trong tệp đã chụp

**Câu 10.** Với Δc=0, B và f cố định, lỗi 1 px ảnh hưởng mạnh nhất khi nào?

- A. Disparity rất lớn
- B. Disparity nhỏ
- C. Ảnh có nhiều kênh
- D. Camera đã lưu PNG

## Bài tập thực hành

### Bài 1 – Cơ bản

Dùng k ô 2 và tăng B từ 0,12 lên 0,24 trong phép tính. Dự đoán điểm tại d=24.

```python
new_b = 0.24
# TODO: dùng stereo_point với cùng pixel và disparity
```

### Bài 2 – Trung bình

Dùng lại cặp Aloe thật từ ô 4. So độ phủ của matcher trước và sau khi kiểm tra trái–phải độc lập, và kiểm tra vùng gần mép vật. Có thể vẽ mặt nạ pixel bị bỏ. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

```python
import numpy as np
# TODO: tính disparity ngược và tạo mask nhất quán
```

### Bài 3 – Thử thách

So hai cấu hình stereo có độ phủ khác nhau. Chốt tiêu chí đánh giá, trình bày nhóm mép vật và nhóm nền ít kết cấu, rồi giải thích phương pháp phù hợp cho phép đo.

```python
settings = [{}, {}]
# TODO: chốt và đánh giá hai cấu hình trên cùng pixel chuẩn
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Rectification làm gì? | Đưa điểm khớp về cùng hàng. |
| d có đơn vị gì? | Pixel. |
| Độ sâu và baseline có quan hệ đơn vị gì? | Cùng đơn vị. |
| Vì sao nên ghép ngược? | Phát hiện cặp không nhất quán. |
| Z rất nhạy ở vùng nào? | Mẫu số disparity hiệu chỉnh nhỏ. |

## Đọc thêm và câu hỏi chuyển bài

Từ một cặp stereo sang nhiều ảnh chụp tự do, làm sao cùng ước lượng camera lẫn điểm 3D? [Structure from Motion và Bundle Adjustment](bai_cv5.06_structure_from_motion_bundle_adjustment.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Cặp tương ứng cùng hàng. B đảo trục, C và D không phải mô hình.
2. **B**. B là khoảng cách vật lý giữa tâm. A thuộc K, C là vật, D là số pixel.
3. **C**. Trừ cột phải khỏi trái. A đảo dấu, B và D dùng hàng.
4. **D**. D làm mất cặp khớp. Các lựa chọn khác không mô tả che khuất.
5. **A**. 600×0,12/24=3. B sai dấu thập phân, C lấy d, D thiếu chia.
6. **B**. 60−50=10. A đảo chiều, C cộng, D lấy tỷ số.
7. **C**. Chia 384/16=24. A nhân, B giữ nguyên, D là hệ số.
8. **D**. Q tái chiếu disparity. Ba việc kia thuộc bước khác.
9. **A**. Chi phí bằng nhau thiếu bằng chứng. B và C gán bừa, D không thay đổi ảnh đã chụp.
10. **B**. Hàm Z nghịch đảo theo d. A ít nhạy hơn, C và D không quyết định độ nhạy.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Tăng B gấp đôi thì Z và X đều gấp đôi.

```python
assert stereo_point(380, 240, 24, k, new_b) == (0.6, 0.0, 6.0)
```

#### Bài 2 – Trung bình

Lật ngang ảnh phải và trái rồi đổi thứ tự vào matcher. Khi lật ngược disparity về lưới ảnh phải, vẫn giữ dấu dương để so độ lớn. Tại một pixel trái hợp lệ, tìm cột bên phải gần nhất theo u − d. So d trái với độ lớn disparity phải tại đó. Độ phủ là tỷ phần pixel trên toàn ảnh. Phép thử đo tính nhất quán giữa hai lượt ghép.

```python
right_disp = model.compute(cv.flip(b, 1), cv.flip(a, 1)).astype("float32") / 16
right_disp = cv.flip(right_disp, 1)
rows, cols = np.indices(disparity.shape)
right_cols = np.rint(cols - disparity).astype(int)
in_frame = (0 <= right_cols) & (right_cols < disparity.shape[1])
paired = right_disp[rows, right_cols.clip(0, disparity.shape[1] - 1)]
both = valid & in_frame & (paired > min_d - 1)
consistent = both & (np.abs(disparity - paired) <= 1.0)
print("độ phủ trước/sau", round(float(valid.mean()), 3),
      round(float(consistent.mean()), 3))
```

Với OpenCV 4.12, độ phủ giảm từ 0,793 xuống 0,711 khi áp kiểm tra chênh lệch ≤ 1 px.

#### Bài 3 – Thử thách

So uniquenessRatio thấp và cao. Ghi tỷ lệ pixel giữ, phân bố chênh lệch trái–phải và ảnh vùng mất khớp. Nếu cần MAE tuyệt đối, dùng thêm chuẩn disp0.pfm, im0.png, im1.png và phạm vi ndisp trong calib.txt của Adirondack-perfect. [Middlebury Adirondack-perfect](https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Adirondack-perfect/)
