# Bài CV5.6 – Structure from Motion và Bundle Adjustment

> **CV5 · 2 buổi** · Buổi 1 dựng điểm thưa từ các track. Buổi 2 tối ưu camera và điểm cùng nhau.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Mô tả pipeline SfM tăng dần với track, pose và tam giác hóa.
- Giải thích bất định tỉ lệ khi chỉ có ảnh monocular.
- Dựng điểm từ nhiều ảnh và kiểm tra mức giảm lỗi chiếu lại khi tối ưu.

## Ôn nhanh kiến thức cần có

CV5.3 dùng PnP. CV5.4 dùng E và chọn pose với độ sâu dương. CV5.5 tam giác hóa. Ôn gradient và bình phương ở 1.9–2.2.

## Mở đầu

Một nhóm chụp nhiều ảnh quanh một tượng gỗ. Không ảnh nào thấy hết tượng. Họ cần biết mỗi ảnh chụp từ đâu và các góc trên tượng nằm ở đâu trong một hệ chung.

## Trực giác

Nhiều ảnh giống các bản vẽ từ các vị trí khác nhau. Bắt đầu với hai bản đủ khác nhau để đặt vài điểm. Mỗi bản vẽ mới giúp thêm điểm và cũng giúp sửa cả những vị trí đã đặt trước đó.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Structure from Motion | Tái tạo cấu trúc từ chuyển động | Tìm camera và cấu trúc từ nhiều ảnh có vùng chồng. | Dựng điểm thưa của một mặt tòa nhà. |
| Feature track | Chuỗi quan sát đặc trưng | Nối cùng điểm vật qua nhiều ảnh. | Góc cửa xuất hiện ở ba ảnh. |
| Bundle Adjustment | Tối ưu đồng thời camera và điểm | Điều chỉnh camera và điểm dựa trên lỗi chiếu lại. | Di chuyển nhẹ camera 3 và tọa độ góc cửa. |
| Gauge freedom | Bậc tự do hệ quy chiếu | Các biến đổi của cả cảnh giữ nguyên hình chiếu. | Tăng gấp đôi cảnh và quãng đường camera. |

### Pipeline và bất định

Trích đặc trưng → ghép và lọc hình học → nối các ghép nhất quán thành track → chọn cặp có độ phủ và thị sai → ước lượng pose ban đầu bằng E → tam giác hóa → thêm ảnh với PnP từ track có điểm 3D → tam giác hóa track mới → tối ưu. Một track nên có tối đa một quan sát cho mỗi ảnh. Điểm dựng ít thị sai, độ sâu âm hoặc residual lớn cần được xem lại. Kết quả thưa có điểm ở đặc trưng rõ. Dựng dày là bước riêng cần thêm khớp bề mặt. [COLMAP SfM tutorial](https://colmap.github.io/tutorial.html)

Một cảnh monocular đã hiệu chuẩn có thể đổi hệ tọa độ bằng quay, tịnh tiến và tỉ lệ toàn cục mà vẫn tạo ra cùng ảnh. Ví dụ điểm là X = 1 m, Z = 5 m, tâm camera thứ hai Cₓ = 0,5 m. Tia x ở camera thứ hai là (1 − 0,5)/5 = 0,1. Nhân **cả ba** độ dài với 2 vẫn cho 0,1. Có thể cố định camera đầu và độ dài một baseline để đặt hệ quy chiếu tùy chọn. Muốn thang đo vật lý cần một mốc độ dài, stereo đã hiệu chuẩn hoặc cảm biến cung cấp thang đo phù hợp.

### Hàm mục tiêu

Khi quan sát điểm j trong ảnh i có pixel $p_{ij}$, chiếu điểm $P_j$ theo tư thế camera i thành $\hat p_{ij}$. Tối ưu tổng $\sum_{(i,j)\in\mathcal O}\rho(\|\hat p_{ij}-p_{ij}\|^2)$. $\mathcal O$ là tập quan sát có mặt, residual đo bằng pixel. Với bình phương thường, $\rho(s)=s$. Ví dụ hai residual dài 3 và 4 px có tổng chi phí 9 + 16 = 25 px². Loss bền vững giảm tác động đuôi lớn nhưng vẫn cần lọc track sai. So RMSE trước và sau, kiểm tra điểm có ở trước camera không, và xem thêm quan sát giữ lại nếu mục tiêu là tổng quát hóa.

## Thực hành Colab

### Ô 1 – Kiểm tra bất định tỉ lệ

Python chuẩn. Một điểm được quan sát từ ba camera giả lập song song, mỗi camera có tâm ở một giá trị X.

```python
def normalized_x(x, z, center):
    return (x - center) / z


centers = (0, 0.5, 1.5)
print([normalized_x(1, 5, c) for c in centers])
print([normalized_x(2, 10, 2 * c) for c in centers])
```

```text
[0.2, 0.1, -0.1]
[0.2, 0.1, -0.1]
```

### Ô 2 – Tam giác hóa track bằng SVD

Dùng NumPy và SciPy trên Colab. Mô phỏng 12 track và ba camera song song, tiêu cự 700 px, điểm chính tạm bằng 0. Hai camera đầu cách nhau 0,5 theo thang tùy chọn. Seed 61 thêm nhiễu 0,35 px. DLT dựng điểm từ hai camera đầu.

```python
import numpy as np

rng = np.random.default_rng(61)
f = 700.
camera_xyz = np.array([[0., 0., 0.], [0.5, 0., 0.], [1.0, 0.12, 0.]])
points_true = rng.uniform([-0.7, -0.5, 3], [0.7, 0.5, 6], (12, 3))


def project(points, centers):
    local = points[None, :, :] - centers[:, None, :]
    return f * local[..., :2] / local[..., 2:]


observed = project(points_true, camera_xyz)
observed += rng.normal(0, 0.35, size=observed.shape)


def triangulate(track, centers, focal):
    k = np.diag([focal, focal, 1.])
    rows = []
    for (u, v), center in zip(track, centers, strict=True):
        p = k @ np.column_stack((np.eye(3), -center))
        rows.extend((u * p[2] - p[0], v * p[2] - p[1]))
    _, _, vt = np.linalg.svd(rows)
    point = vt[-1]
    return point[:3] / point[3]


seed_points = np.array([triangulate(track, camera_xyz[:2], f)
                        for track in observed[:2].transpose(1, 0, 2)])
print(seed_points.shape, bool(np.all(seed_points[:, 2] > 0)))
```

```text
(12, 3) True
```

### Ô 3 – Giảm residual trên cả ba ảnh

Chạy sau ô 2. Camera thứ ba ban đầu có lỗi theo X và Y. Cố định hai camera đầu, hướng quay của cả ba và Z tâm thứ ba. Tối ưu hai tọa độ của tâm thứ ba cùng điểm 3D. Đây là BA rút gọn. Kết quả số cụ thể phụ thuộc các thư viện.

```python
from scipy.optimize import least_squares


def unpack(params):
    third = np.array([params[0], params[1], 0.])
    centers = np.vstack((camera_xyz[:2], third))
    points = params[2:].reshape(-1, 3)
    return centers, points


def residual(params):
    centers, points = unpack(params)
    return (project(points, centers) - observed).ravel()


def rmse_per_point(residuals):
    return np.sqrt(np.mean(np.sum(residuals.reshape(-1, 2) ** 2, axis=1)))


initial = np.r_[1.15, 0.05, seed_points.ravel()]
lower = np.full_like(initial, -np.inf)
lower[4::3] = 0.1  # Z dương cho mọi điểm vì các camera cùng Z=0.
fit = least_squares(residual, initial, bounds=(lower, np.inf))
after = rmse_per_point(fit.fun)
before = rmse_per_point(residual(initial))
print("RMSE (px)", round(before, 3), "→", round(after, 3))
print("tâm ảnh 3", tuple(round(float(value), 3) for value in fit.x[:2]))
print("giảm lỗi", bool(fit.success and after < before))
```

```text
RMSE (px) 15.303 → 0.307
tâm ảnh 3 (0.999, 0.12)
giảm lỗi True
```

## Lỗi thường gặp

- Gọi bản tái tạo monocular là mét khi chưa có thang đo. Ghi đơn vị tùy chọn và chỉ quy đổi khi có kích thước tham chiếu.
- Chọn cặp khởi tạo chỉ theo số lượng match. Xem thị sai và phân bố điểm trên ảnh.
- Tin tổng RMSE thấp khi chỉ có ít track tốt. Báo số camera, số điểm, độ dài track và kiểm tra ảnh lỗi.

## Ứng dụng thực tế

- Tái tạo điểm thưa từ ảnh công trình để khảo sát góc chụp.
- Dựng hình vật thể trong trưng bày số từ bộ ảnh đi vòng.

## Tóm tắt

- Track nối quan sát của cùng điểm qua ảnh.
- SfM xen kẽ ước lượng pose, dựng điểm và tối ưu.
- Dữ liệu monocular cần mốc ngoài để quy đổi thang đo vật lý.

```text
Đặc trưng → ghép → track → cặp đầu → tam giác hóa
                           thêm ảnh bằng PnP → BA → điểm thưa
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** SfM đầu ra chính là gì?

- A. Chỉ màu nền
- B. Độ sâu mỗi pixel luôn đầy đủ
- C. Camera và cấu trúc 3D
- D. Một nhãn lớp

**Câu 2.** Track liên kết gì?

- A. Cùng điểm qua nhiều ảnh
- B. Mọi pixel trong ảnh
- C. Hai seed
- D. Các lô ngẫu nhiên

**Câu 3.** BA tối ưu mục tiêu nào?

- A. Kích thước file
- B. Lỗi chiếu lại
- C. Số kênh RGB
- D. Chỉ chiều dài baseline

**Câu 4.** SfM monocular cần gì để quy đổi mét?

- A. FPS
- B. Số kênh ảnh
- C. Tên ống kính
- D. Mốc độ dài hoặc thông tin thang đo

### Vận dụng

**Câu 5.** P có X=1,Z=5 và Cₓ=0,5. Tia x?

- A. 0,1
- B. 0,2
- C. 0,5
- D. 2,5

**Câu 6.** Hai residual dài 3 và 4 px. Tổng bình phương?

- A. 7
- B. 25
- C. 5
- D. 12

**Câu 7.** Muốn thêm ảnh thấy sẵn nhiều điểm 3D của bản đồ. Dùng gì?

- A. Palette
- B. PFM
- C. PnP
- D. Max pooling

**Câu 8.** Nhân cả điểm và tâm camera với 2, phép chia phối cảnh cho gì?

- A. Mọi u gấp đôi
- B. Mọi v gấp đôi
- C. Camera đứng yên
- D. Cùng pixel lý tưởng

### Phân tích

**Câu 9.** Nhiều đối sánh nhưng gần như không dịch camera. Rủi ro?

- A. Độ sâu kém xác định
- B. Luôn chính xác hơn
- C. K tự tăng
- D. Độ phân giải gấp đôi

**Câu 10.** RMSE giảm sau BA trên cùng tập fit. Kết luận nào phù hợp?

- A. Mọi khoảng cách đúng theo mét
- B. Fit khớp hơn trên tập đó
- C. Mọi track đều đúng
- D. Mọi ảnh mới sẽ có lỗi thấp

## Bài tập thực hành

### Bài 1 – Cơ bản

Đổi hệ số scale từ 2 thành 3 trong ô 1. Giữ lại cùng các tia nhìn.

```python
scale = 3
# TODO: đổi đồng thời X, Z và mọi tâm camera
```

### Bài 2 – Trung bình

Dùng bộ ảnh South Building. Dựng một mô hình thưa bằng COLMAP và báo số ảnh đã đăng ký, số điểm, độ dài track trung bình. Dùng máy có COLMAP thay cho Python Colab nếu tiện. [COLMAP Datasets](https://demuc.de/colmap/datasets/) · [COLMAP tutorial](https://colmap.github.io/tutorial.html)

```python
from pathlib import Path
images = Path("south-building/images")
# TODO: xác định thư mục ảnh và xuất thống kê mô hình thưa
```

### Bài 3 – Thử thách

Tạo tập track có vài quan sát sai và so hai cách tối ưu. Tiêu chí gồm camera giữ lại, sai số chiếu và số track đã lọc.

```python
settings = ("linear", "soft_l1")
# TODO: giữ cùng quan sát lỗi và so hai kết quả
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| SfM dựng gì? | Tư thế camera và điểm 3D thưa. |
| Cặp đầu nên có gì? | Nhiều cặp đúng với thị sai đủ. |
| BA đổi những đại lượng nào? | Camera và điểm, tùy biến cố định. |
| Thang mét lấy ở đâu? | Mốc vật lý hoặc cảm biến có thang đo. |
| Dữ liệu thưa có hết mọi bề mặt không? | Chỉ có điểm ở các track dựng được. |

## Đọc thêm và câu hỏi chuyển bài

Nếu camera cần biết vị trí ngay khi đang di chuyển và có thể quay lại chỗ cũ, pipeline thay đổi thế nào? [Chuyển động camera và Visual SLAM](bai_cv5.07_chuyen_dong_camera_visual_slam.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **C**. C mô tả pose và điểm. A và D là thông tin ảnh, B thuộc dựng dày.
2. **A**. Track chứa quan sát tương ứng. B, C, D không có nhận dạng điểm.
3. **B**. BA dựa trên residual hình chiếu. Ba mục kia không đo khớp ảnh.
4. **D**. Cần ràng buộc thang vật lý. A, B, C không cung cấp khoảng cách.
5. **A**. (1−0,5)/5=0,1. B quên camera, C quên chia, D nhân.
6. **B**. 9+16=25. A cộng thường, C là căn, D lấy tích.
7. **C**. PnP dùng cặp 3D–2D. A, B, D không ước lượng pose.
8. **D**. Tử và mẫu cùng nhân 2. A, B quên mẫu, C nói về chuyển động sai.
9. **A**. Thiếu thị sai khiến tam giác hóa nhạy. B, C, D không suy ra.
10. **B**. Điểm số chỉ minh chứng trên quan sát đã tối ưu. A, C, D cần thêm dữ liệu.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Kết quả giữ nguyên vì tử và mẫu cùng tăng.

```python
assert [normalized_x(scale, 5 * scale, scale * c) for c in centers] == [
    normalized_x(1, 5, c) for c in centers
]
```

#### Bài 2 – Trung bình

Tạo một database, trích đặc trưng, ghép exhaustive trên tập con có ảnh chồng, chạy mapper. Dùng lệnh model_analyzer với đường dẫn đến thư mục mô hình chứa cameras, images và points3D. Nếu mapper tách cảnh thành nhiều mô hình, ghi số mô hình và chọn mô hình đăng ký nhiều ảnh nhất để báo.

#### Bài 3 – Thử thách

Thêm nhiễu lớn ở đúng vài tọa độ. Chạy least_squares với loss linear và soft_l1, ghi f_scale theo px. So sai số trên các quan sát sạch và sai lệch tâm so với chuẩn mô phỏng.
