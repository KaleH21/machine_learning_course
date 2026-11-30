# Bài CV5.1 – Mô hình camera và hệ tọa độ

> **CV5 · 2 buổi** · Buổi 1 theo dấu một điểm từ thế giới tới ảnh. Buổi 2 kiểm tra ngoại tham số và thay đổi kích thước ảnh.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Tính pixel từ một điểm 3D bằng camera pinhole.
- Phân biệt tọa độ thế giới, camera và ảnh.
- Đọc nội tham số K, ngoại tham số R, t và tìm tâm camera.

## Ôn nhanh kiến thức cần có

Ôn nhân ma trận ở 1.8, tọa độ ảnh ở CV1.5 và tọa độ đồng nhất ở CV1.11. Dùng x cho cột, y cho hàng, gốc ảnh ở góc trên trái.

## Mở đầu

Trên bàn có hai hộp giống nhau. Hộp xa chiếm ít pixel hơn hộp gần. Khi muốn đo chiều dài thật từ ảnh, bạn phải biết hộp ở đâu so với camera và các pixel được tạo ra theo quy tắc nào.

## Trực giác

Nhìn qua một lỗ nhỏ, mọi điểm trên vật gửi một tia về cùng một tâm. Hai điểm nằm dọc cùng một tia chồng nhau trên ảnh. Vì thế một pixel cho biết hướng nhìn, còn khoảng cách dọc tia phải đến từ thông tin khác.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Pinhole camera | Camera lỗ kim | Mô hình chiếu qua một tâm với phép chia phối cảnh. | Vật xa gấp đôi chiếm khoảng nửa chiều rộng pixel. |
| Intrinsics | Nội tham số | Tham số đổi tia chuẩn hóa thành tọa độ pixel. | Tiêu cự theo pixel và tâm ảnh quang học. |
| Extrinsics | Ngoại tham số | Phép quay và tịnh tiến giữa hai hệ tọa độ. | Đổi tọa độ bàn sang hệ camera. |
| Principal point | Điểm chính | Giao của trục quang học với mặt phẳng ảnh lý tưởng. | (320, 240) pixel. |
| Camera center | Tâm camera | Vị trí gốc hệ camera viết trong hệ thế giới. | (1, 0, 0) m. |

### Ba bước chiếu

1. $P_c = R P_w + t$. Điểm $P_w$ và $P_c=(X,Y,Z)$ dùng cùng đơn vị, ví dụ mét. $R$ là ma trận quay 3 × 3 không đơn vị. $t$ là vectơ 3 thành phần trong quy ước thế giới sang camera. Khi camera ở tâm $C_w$, $t=-RC_w$ và $C_w=-R^Tt$. Ví dụ $R=I$ và $C_w=(1,0,0)$ cho $t=(-1,0,0)$. Điểm thế giới (2,1,4) thành (1,1,4) m.
2. Chia cho độ sâu dọc trục quang học, $x=X/Z$, $y=Y/Z$. Trong ví dụ, (x,y) = (0,25; 0,25) không đơn vị. Chỉ xét $Z>0$ cho vật trước camera.
3. Với độ xiên trục bằng 0, $u=f_xx+c_x$, $v=f_yy+c_y$. $u,v$ là pixel. $f_x,f_y$ là tiêu cự tính theo pixel, $c_x,c_y$ là tọa độ điểm chính. Dùng $f_x=800$, $f_y=600$, $c_x=320$, $c_y=240$ được (520,390) pixel.

| Thành phần | Hàng của K |
|---|---|
| u | fₓ, 0, cₓ |
| v | 0, fᵧ, cᵧ |
| Tọa độ đồng nhất | 0, 0, 1 |

Ở mô hình lý tưởng, $[u,v,1]^T$ tỷ lệ với $K[R\mid t][P_w,1]^T$. Kích thước của K là 3 × 3, của ma trận ghép ngoại tham số là 3 × 4. Nếu bỏ qua méo ống kính, mọi điểm dọc cùng một tia có cùng tỷ số X/Z và Y/Z. Khi tính đo lường, quy ước hướng R và đơn vị của t cần theo nguồn dữ liệu. [OpenCV Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

### Đổi lưới ảnh

Nếu ứng dụng đổi gốc ở pixel (a,b) rồi co tọa độ theo hai hệ số $s_x,s_y$, thì $u'=s_x(u-a)$ và $v'=s_y(v-b)$. Vì vậy tiêu cự và điểm chính phải được đổi cùng phép biến đổi, còn R và t giữ nguyên. Ví dụ crop từ (20,10) rồi giảm nửa cho (520,390) thành (250,190) pixel. Một số thư viện resize dùng quy ước tâm pixel nửa ô. Với công việc cần độ chính xác dưới pixel, áp dụng đúng ánh xạ tọa độ của thư viện.

## Thực hành Colab

### Ô 1 – Chiếu một điểm từ thế giới ra ảnh

Python chuẩn. Mỗi điểm là bộ ba số tính bằng mét. K được lưu gọn thành bốn số pixel.

```python
def world_to_camera(point, rotation, translation):
    # Mỗi hàng R cho một thành phần trong hệ camera.
    return tuple(sum(a * b for a, b in zip(row, point)) + shift
                 for row, shift in zip(rotation, translation))


def pinhole(point, intrinsics):
    x, y, z = point
    if z <= 0:
        raise ValueError("Cần điểm trước camera")
    fx, fy, cx, cy = intrinsics
    return fx * x / z + cx, fy * y / z + cy


identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
k = (800, 600, 320, 240)
pc = world_to_camera((2, 1, 4), identity, (-1, 0, 0))
print(pc, pinhole(pc, k))
```

```text
(1, 1, 4) (520.0, 390.0)
```

### Ô 2 – Kiểm tra tính nhất quán sau crop và scale

Sau ô 1. Tự đổi K rồi so với đổi pixel trực tiếp. Dữ liệu ở hai ô đều là mô phỏng, không dùng ngẫu nhiên.

```python
def crop_and_scale(k, origin, scale):
    fx, fy, cx, cy = k
    a, b = origin
    sx, sy = scale
    return sx * fx, sy * fy, sx * (cx - a), sy * (cy - b)


origin, scale = (20, 10), (0.5, 0.5)
changed_k = crop_and_scale(k, origin, scale)
before = pinhole(pc, k)
after = pinhole(pc, changed_k)
manual = tuple(s * (p - o) for s, p, o in zip(scale, before, origin))
print(changed_k, after)
assert after == manual
```

```text
(400.0, 300.0, 150.0, 115.0) (250.0, 190.0)
```

## Lỗi thường gặp

- Đọc t như vị trí camera. Tính tâm từ −Rᵀt và thử trường hợp R bằng I.
- Trộn milimét và mét giữa điểm và t. Đổi tất cả khoảng cách về cùng đơn vị.
- Resize hoặc crop nhưng giữ K cũ. Chiếu cùng điểm theo hai cách và so sai lệch.

## Ứng dụng thực tế

- Định vị linh kiện trong ảnh kho để ghép với dữ liệu robot.
- Chiếu mô hình nội thất lên video để kiểm tra tính thẳng hàng.

## Tóm tắt

- Đổi từ hệ thế giới sang camera trước.
- Chia cho độ sâu rồi đưa tia sang pixel bằng K.
- Cập nhật K khi đổi lưới ảnh.

```text
P thế giới → R, t → P camera → chia cho Z → tia → K → pixel
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Camera pinhole chiếu qua đâu?

- A. Tâm chiếu
- B. Mọi góc ảnh
- C. Một đường ngang
- D. Hai cảm biến

**Câu 2.** K chứa đại lượng nào?

- A. Tâm camera thế giới
- B. Tiêu cự theo pixel
- C. Độ sâu từng vật
- D. Vectơ t

**Câu 3.** Quan hệ dùng trong bài là gì?

- A. P_w=RP_c+t
- B. P_c=K P_w
- C. P_c=RP_w+t
- D. P_c=P_w+K

**Câu 4.** Sau phép chiếu một pixel xác định gì?

- A. Điểm 3D duy nhất
- B. Đơn vị mét
- C. R của mọi ảnh
- D. Một tia lý tưởng

### Vận dụng

**Câu 5.** X=2, Z=4, fₓ=100, cₓ=20. u bằng bao nhiêu?

- A. 70
- B. 50
- C. 220
- D. 120

**Câu 6.** R=I và t=(−2,0,0). Tâm camera ở đâu?

- A. (0,0,0)
- B. (2,0,0)
- C. (−2,0,0)
- D. (0,2,0)

**Câu 7.** Ảnh có fₓ=800, giảm nửa chiều ngang. fₓ mới?

- A. 800
- B. 200
- C. 400
- D. 1600

**Câu 8.** Điểm (320,240), crop gốc (20,10) chưa scale. Pixel mới?

- A. (320,240)
- B. (340,250)
- C. (310,220)
- D. (300,230)

### Phân tích

**Câu 9.** Khi Z<0 nhưng vẫn tính được u,v, nhận điểm thế nào?

- A. Điểm sau camera phải loại
- B. Điểm gần nhất
- C. Tự gán Z=1
- D. Giữ vì nằm trong khung

**Câu 10.** Hai điểm (1,1,2) và (2,2,4) cho kết quả nào?

- A. Khác v
- B. Cùng u và v
- C. Khác u
- D. Đều là tâm camera

## Bài tập thực hành

### Bài 1 – Cơ bản

Chiếu điểm (1,2,5) trong hệ camera. Tính tia rồi dùng K từ ô 1.

```python
point = (1, 2, 5)
# TODO: dùng pinhole để kiểm tra phép tính tay
```

### Bài 2 – Trung bình

Đọc K camera trái từ calib.txt của Adirondack-perfect. Chiếu điểm camera (0,1; 0,2; 1) m rồi thử giảm nửa lưới. [Middlebury Adirondack-perfect](https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Adirondack-perfect/)

```python
from pathlib import Path
text = Path("calib.txt").read_text()
# TODO: tách hàng cam0 rồi chiếu và đổi lưới
```

### Bài 3 – Thử thách

Thiết kế kiểm thử để phân biệt việc quên đổi chiều ngoại tham số với việc quên đổi K sau crop. Tiêu chí gồm một camera có quay và các điểm có kết quả số để đối chiếu.

```python
cases = []
# TODO: thêm camera quay và các điểm chuẩn vào bảng kiểm thử
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Pinhole chiếu qua đâu? | Một tâm camera. |
| K thuộc hệ nào? | Đổi tia hệ camera sang pixel. |
| R và t ở đây theo chiều nào? | Từ thế giới sang camera. |
| Camera nằm ở đâu trong hệ thế giới? | −Rᵀt. |
| Điều kiện điểm trước camera? | Z dương. |

## Đọc thêm và câu hỏi chuyển bài

Đường thẳng ở rìa ảnh có thể bị cong. Ta dùng dữ liệu nào để ước lượng méo? [Hiệu chuẩn và khử méo ống kính](bai_cv5.02_hieu_chuan_khu_meo_ong_kinh.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Tia đi qua một tâm. B và C là hình học ảnh, D đòi thêm camera.
2. **B**. K chứa thông số lưới chiếu. A và D liên quan ngoại tham số, C phụ thuộc điểm.
3. **C**. C dùng đúng chiều thế giới sang camera. A đảo chiều, B và D trộn ma trận nội tham số.
4. **D**. Độ sâu còn tự do. A gán dư thông tin, B và C không rút từ một pixel.
5. **A**. 100 × 2/4 + 20 = 70. B thiếu tâm, C quên chia, D nhầm tỷ số.
6. **B**. C_w=−t. A bỏ t, C giữ sai dấu, D đổi trục.
7. **C**. Tiêu cự tính theo pixel giảm nửa. A giữ lưới cũ, B giảm quá, D tăng gấp đôi.
8. **D**. Trừ gốc theo từng trục. A bỏ crop, B cộng, C đảo offset.
9. **A**. Kiểm tra chiều sâu trước khi dùng pixel. B và C diễn giải sai, D chỉ kiểm tra 2D.
10. **B**. Các tỷ số bằng nhau. A và C sai do bỏ chia Z, D nhầm với gốc.

### Lời giải thực hành

#### Bài 1 – Cơ bản

u = 800 × 0,2 + 320 = 480 và v = 600 × 0,4 + 240 = 480.

```python
assert pinhole(point, k) == (480, 480)
```

#### Bài 2 – Trung bình

Dòng cam0 có các hàng cách bằng dấu chấm phẩy. Đọc hai phần tử đường chéo tiêu cự và phần tử cột cuối ở hai hàng đầu.

```python
row = next(line for line in text.splitlines() if line.startswith("cam0="))
rows = [list(map(float, r.split()))
        for r in row.split("=", 1)[1].strip("[]").split(";")]
real_k = rows[0][0], rows[1][1], rows[0][2], rows[1][2]
xyz = (0.1, 0.2, 1)
a = pinhole(xyz, real_k)
b = pinhole(xyz, crop_and_scale(real_k, (0, 0), (0.5, 0.5)))
assert b == tuple(v / 2 for v in a)
print(a, b)
```

#### Bài 3 – Thử thách

Dùng R quay 90° quanh Z, tâm ở (1,0,0). t = (0,−1,0). Điểm (1,1,4) thành (−1,0,4), chiếu được (120,240). Crop (20,10) và scale 0,5 cho (50,115). Kiểm tra riêng bước 3D và bước 2D để khoanh lỗi.
