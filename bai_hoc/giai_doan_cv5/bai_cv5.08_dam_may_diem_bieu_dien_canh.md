# Bài CV5.8 – Đám mây điểm và biểu diễn cảnh

> **CV5 · 2 buổi** · Buổi 1 dựng đám mây từ RGB-D. Buổi 2 đăng ký hai đám mây và chọn dạng lưu cảnh.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Chiếu ngược RGB-D thành điểm có màu với nội tham số đúng.
- Thử đăng ký hai đám mây và đọc sai số kèm độ phủ.
- Phân biệt đám mây, mesh, voxel, NeRF và Gaussian Splatting theo đầu ra cần dùng.

## Ôn nhanh kiến thức cần có

CV5.1 dùng phép chiếu pinhole. CV5.5 suy độ sâu và mặt nạ hợp lệ. CV5.7 nối hệ tọa độ bằng biến đổi cứng.

## Mở đầu

Camera quét một góc phòng từ hai vị trí. Cùng một góc bàn xuất hiện tại hai tọa độ camera khác nhau. Ghép tọa độ về cùng hệ giúp bản đồ không có hai chiếc bàn chồng lệch.

## Trực giác

Từng đám mây là một trang giấy can có chấm đánh dấu. Để ghép hai trang, thử đặt gần đúng trước, nối các chấm lân cận rồi dời cho chúng trùng hơn. Nếu hai trang chỉ chung một mảnh nhỏ hoặc rất nhiều chấm giống nhau, phép ghép dễ bị lệch.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| RGB-D | Ảnh màu và độ sâu | Màu và khoảng cách theo pixel, cần biết lưới đã đăng ký hay chưa. | Một pixel có RGB và Z=2 m. |
| Back-projection | Chiếu ngược | Dùng pixel và độ sâu để tìm tọa độ 3D. | Pixel lệch tâm cho X khác 0. |
| Point cloud | Đám mây điểm | Tập điểm rời rạc, có thể kèm màu và pháp tuyến. | Các mẫu trên mặt bàn. |
| Registration | Đăng ký đám mây | Đưa dữ liệu nguồn vào hệ đích. | Biến đổi điểm từ camera 1 sang camera 2. |
| Iterative Closest Point | Ghép điểm gần nhất lặp | Lặp ghép cặp và cập nhật phép biến đổi. | Ghép điểm mặt bàn ở hai góc chụp. |

### RGB-D sang đám mây

Nếu depth lưu Z dọc trục quang học, dùng $X=(u-c_x)Z/f_x$, $Y=(v-c_y)Z/f_y$. Pixel u,v, điểm chính cₓ,cᵧ và tiêu cự fₓ,fᵧ đều theo px. Đầu ra cùng đơn vị Z. Với u=420, v=240, cₓ=320, cᵧ=240, fₓ=fᵧ=500 px và Z=2 m, điểm là (0,4;0;2) m. Nếu cảm biến lưu khoảng cách dọc tia, phải chuẩn hóa độ dài tia trước khi nhân. Bỏ depth 0 hay không hợp lệ theo định dạng. Nếu RGB và depth có hai K hoặc lưới khác nhau, cần hiệu chuẩn chéo rồi đăng ký màu đúng vị trí.

### Đăng ký

ICP point-to-point bắt đầu từ biến đổi ban đầu. Ở mỗi lượt, tìm điểm đích gần nhất trong bán kính cho trước, rồi cập nhật phép quay và dịch để giảm tổng bình phương khoảng cách cặp. Với chỉ phép tịnh tiến và các cặp đã biết, cập nhật là trung bình của đích trừ nguồn. Ví dụ hai cặp cần dịch +0,1 m và +0,3 m theo x thì cập nhật +0,2 m, mỗi cặp còn 0,1 m residual. Với phép quay, có thể tìm biến đổi cứng giữa cặp bằng SVD và kiểm tra định thức để tránh phản xạ. ICP thường cần khởi tạo đủ gần và đủ phần chồng. Báo cả tỷ lệ cặp tìm được và RMSE trên cặp. [Open3D ICP](https://www.open3d.org/docs/release/tutorial/pipelines/icp_registration.html)

### Chọn cách biểu diễn

| Kiểu | Dữ liệu giữ lại | Tác vụ phù hợp |
|---|---|---|
| Point cloud | Mẫu điểm rời rạc | Đo khoảng cách và xem độ phủ. |
| Mesh | Đỉnh và các mặt nối | Diện tích bề mặt hoặc mô hình in 3D khi đã kiểm tra kín. |
| Voxel | Ô thể tích 3D có trạng thái chiếm chỗ hoặc giá trị | Lập bản đồ vật cản hoặc hợp nhất depth trên lưới. |
| NeRF | Trường bức xạ liên tục học từ ảnh | Kết xuất góc nhìn mới bằng lấy mẫu tia. |
| 3D Gaussian Splatting | Tập Gaussian 3D có màu và độ mờ | Kết xuất góc nhìn bằng chiếu các Gaussian lên ảnh. |

Chất lượng kết xuất và độ đúng hình học là hai đại lượng cần kiểm tra riêng khi mang mô hình đi đo. [NeRF](https://arxiv.org/abs/2003.08934) · [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

## Thực hành Colab

### Ô 1 – Chiếu ngược khung RGB-D nhỏ

Python chuẩn. Dữ liệu tự tạo 2 × 2. Mỗi depth là Z theo mm, 0 nghĩa là không có số đo. K tính theo pixel.

```python
def back_project(u, v, z, k):
    if z <= 0:
        return None
    fx, fy, cx, cy = k
    return (u - cx) * z / fx, (v - cy) * z / fy, z


rgb = [[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (0, 0, 0)]]
depth_mm = [[2000, 2000], [1000, 0]]
k = (500, 500, 0, 0)
cloud = []
for v, row in enumerate(depth_mm):
    for u, raw in enumerate(row):
        point = back_project(u, v, raw / 1000, k)
        if point is not None:
            cloud.append((point, rgb[v][u]))
print(cloud)
```

```text
[((0.0, 0.0, 2.0), (255, 0, 0)), ((0.004, 0.0, 2.0), (0, 255, 0)),
 ((0.0, 0.002, 1.0), (0, 0, 255))]
```

### Ô 2 – Thử ICP chỉ tịnh tiến

Dùng Python chuẩn. Bốn điểm mô phỏng cách xa nhau. Nguồn được sinh bằng cách dịch đích +0,2 m theo x. Đăng ký nguồn về đích với khoảng cách ghép tối đa 0,5 m.

```python
from math import dist, sqrt


def shift(points, delta):
    return [tuple(x + dx for x, dx in zip(p, delta)) for p in points]


def nearest_pairs(source, target, limit):
    pairs = []
    for p in source:
        best = min(target, key=lambda q: dist(p, q))
        if dist(p, best) <= limit:
            pairs.append((p, best))
    return pairs


def registration_scores(pairs, count):
    squared = [dist(a, b) ** 2 for a, b in pairs]
    rmse = sqrt(sum(squared) / len(squared)) if squared else None
    return len(pairs) / count, rmse


target = [(0, 0, 1), (2, 0, 1), (0, 2, 1), (0, 0, 3)]
source = shift(target, (0.2, 0, 0))
pairs = nearest_pairs(source, target, 0.5)
delta = tuple(sum(b[i] - a[i] for a, b in pairs) / len(pairs)
              for i in range(3))
registered = shift(source, delta)
for cloud_points in (source, registered):
    matched = nearest_pairs(cloud_points, target, 0.5)
    fitness, rmse = registration_scores(matched, len(cloud_points))
    print(f"phủ={fitness:.2f}, RMSE={rmse:.3f} m")
print("dịch nguồn sang đích", tuple(round(v, 2) for v in delta))
```

```text
phủ=1.00, RMSE=0.200 m
phủ=1.00, RMSE=0.000 m
dịch nguồn sang đích (-0.2, 0.0, 0.0)
```

## Lỗi thường gặp

- Dùng depth nguyên theo mm như mét. Đọc hệ số giá trị thô theo định dạng.
- Trộn K của depth với pixel RGB khi hai lưới chưa đăng ký. Đồng bộ khung và kiểm tra phép chiếu chéo.
- Chỉ báo RMSE rất thấp với ít cặp khớp. Báo tỷ lệ phủ và dùng hình hoặc mốc kiểm tra độc lập.

## Ứng dụng thực tế

- Ghép các lượt quét để kiểm tra biên dạng trên dây chuyền.
- Dựng bản đồ vật cản có voxel cho robot trong nhà.

## Tóm tắt

- Chiếu ngược khi biết độ sâu và K.
- ICP dùng cặp lân cận và cần khởi tạo phù hợp.
- Chọn biểu diễn theo công việc đo, lập bản đồ hay kết xuất.

```text
RGB + depth + K → tia và Z → điểm có màu → đăng ký → hệ chung
                                                    ├→ mesh hoặc voxel
                                                    └→ dữ liệu cho diễn giải cảnh
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** RGB-D có gì bên cạnh màu?

- A. Độ sâu
- B. Tập từ
- C. Nhãn video
- D. Pose robot luôn có

**Câu 2.** ICP chuẩn bị bước cập nhật bằng gì?

- A. Đổi tên file
- B. Ghép điểm gần
- C. Chuyển RGB sang xám
- D. Chọn nhãn

**Câu 3.** Mesh có gì mà đám mây cơ bản không có?

- A. Tọa độ
- B. Điểm mẫu
- C. Mặt nối các đỉnh
- D. Màu

**Câu 4.** Voxel chia cảnh thành gì?

- A. Các tia
- B. Ảnh xám
- C. Tên camera
- D. Ô 3D

### Vận dụng

**Câu 5.** u=420, cₓ=320, fₓ=500, Z=2 m. X?

- A. 0,4 m
- B. 1 m
- C. 2 m
- D. 100 m

**Câu 6.** Depth thô 2000 mm. Giá trị theo mét?

- A. 2000
- B. 2
- C. 20
- D. 0,2

**Câu 7.** Nguồn xa đích +0,2 m trên x. Dịch nguồn bao nhiêu để trùng?

- A. +0,2 m
- B. +0,4 m
- C. −0,2 m
- D. 0

**Câu 8.** RMSE của ICP chỉ trên cặp được giữ là 0,01 m. Đọc thêm gì?

- A. Kích thước file
- B. Tên tệp
- C. Số kênh màu
- D. Tỷ lệ điểm ghép được

### Phân tích

**Câu 9.** Depth là khoảng cách dọc tia, nhưng công thức nhận Z. Làm gì?

- A. Tính điểm bằng độ dài trên tia đã chuẩn hóa
- B. Dùng raw trực tiếp như Z
- C. Nhân z với cả fₓ và fᵧ
- D. Đổi sang RGB trước

**Câu 10.** Mô hình Gaussian kết xuất đẹp. Kết luận đo chiều dài nào phù hợp?

- A. Mọi kích thước đúng
- B. Cần kiểm tra hình học riêng
- C. Sai số bằng 0
- D. Đã có mesh kín

## Bài tập thực hành

### Bài 1 – Cơ bản

Thay depth pixel (1,0) bằng 1.000 mm. Kiểm tra X theo mét.

```python
z = 1000 / 1000
# TODO: gọi back_project cho pixel (1,0)
```

### Bài 2 – Trung bình

Dùng hai đám mây thật trong Open3D DemoICPPointClouds. Chạy với khởi tạo trong tutorial, đổi ngưỡng khớp và ghi fitness, RMSE. Nếu chưa có Open3D, chạy cài đặt ở ô riêng trên Colab. [Open3D ICP và dữ liệu mẫu](https://www.open3d.org/docs/release/tutorial/pipelines/icp_registration.html)

```python
import numpy as np
import open3d as o3d

data = o3d.data.DemoICPPointClouds()
# TODO: nạp hai đám mây đầu và thử hai ngưỡng ICP
```

### Bài 3 – Thử thách

Tạo phép thử đăng ký với hai mức phủ khác nhau và một khởi tạo sai. Tiêu chí gồm sai số trên cặp giữ, độ phủ và minh họa lỗi ghép đối xứng.

```python
experiments = []
# TODO: tạo dữ liệu và so độ phủ cùng sai số đăng ký
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Depth cần quy đổi gì? | Giá trị thô về mm hoặc mét. |
| RGB-D dùng K nào? | K của lưới depth đã dùng để chiếu ngược. |
| ICP tìm cặp bằng gì? | Điểm đích gần nhất trong vùng cho phép. |
| Độ phủ giúp đọc gì? | Tỷ lệ điểm thực sự có cặp. |
| NeRF và Gaussian Splatting phục vụ gì? | Kết xuất góc nhìn mới. |

## Đọc thêm và câu hỏi chuyển bài

Làm sao chứng minh một phép đo camera đạt sai số cho phép trên vật chuẩn chưa dùng khi hiệu chuẩn? [Project CV-5 · Đo bằng camera hoặc dựng 3D](bai_cv5.09_project_do_camera_dung_3d.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. RGB-D bổ sung độ sâu. B, C, D không là thành phần mặc định.
2. **B**. Ghép điểm cung cấp cặp cần tối ưu. A, C, D không đặt ràng buộc 3D.
3. **C**. Topology mặt là điểm phân biệt. A, B và D có thể xuất hiện ở đám mây.
4. **D**. Voxel là phần tử thể tích. A và B là nhìn ảnh, C là metadata.
5. **A**. 100×2/500=0,4. B và C sai tỷ lệ, D lấy chênh pixel.
6. **B**. Chia 1000. A giữ mm, C và D sai hệ số.
7. **C**. Dịch ngược dấu. A và B đi xa hơn, D không sửa.
8. **D**. Độ phủ cho biết mức đại diện của RMSE. A, B, C không đo phần ghép.
9. **A**. Độ dài ray khác Z ngoài trục. B và C sai hình học, D không đổi đại lượng.
10. **B**. Chất lượng ảnh chưa xác minh đo lường. A, C, D là suy diễn thêm.

### Lời giải thực hành

#### Bài 1 – Cơ bản

X bằng 1/500=0,002 m.

```python
assert back_project(1, 0, z, k) == (0.002, 0.0, 1.0)
```

#### Bài 2 – Trung bình

Đọc hai tệp đầu, cài transform ban đầu từ ví dụ của tài liệu. Báo kết quả trước/sau cùng một ngưỡng đánh giá để so trực tiếp.

```python
source, target = [o3d.io.read_point_cloud(p) for p in data.paths[:2]]
initial = np.array([[0.862, 0.011, -0.507, 0.5],
                    [-0.139, 0.967, -0.215, 0.7],
                    [0.487, 0.255, 0.835, -1.4],
                    [0.0, 0.0, 0.0, 1.0]])
api = o3d.pipelines.registration
for threshold in (0.02, 0.05):
    fit = api.registration_icp(source, target, threshold, initial,
                               api.TransformationEstimationPointToPoint())
    check = api.evaluate_registration(source, target, 0.05, fit.transformation)
    print(threshold, check.fitness, check.inlier_rmse)
```

#### Bài 3 – Thử thách

Dùng mặt phẳng lặp hoặc ô vuông lưới, xóa các vùng khác nhau ở hai phía. Với đăng ký bị dịch một ô, cặp còn lại có thể rất gần dù phép biến đổi sai. So thêm một bộ mốc độc lập hoặc transform thật.
