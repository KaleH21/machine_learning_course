# Bài CV5.7 – Chuyển động camera và Visual SLAM

> **CV5 · 2 buổi** · Buổi 1 tích lũy chuyển động và đo drift. Buổi 2 thử đóng vòng và kiểm tra quỹ đạo.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Phân biệt visual odometry với visual SLAM.
- Nối biến đổi theo đúng hướng và chẩn đoán drift.
- Đo lỗi quỹ đạo trong ví dụ có hệ quy chiếu chung và phân tích ràng buộc vòng lặp.

## Ôn nhanh kiến thức cần có

CV5.3 dùng PnP. CV5.4 mô tả tư thế tương đối. CV5.6 phân tích thang đo và giảm lỗi chiếu lại.

## Mở đầu

Một robot rời điểm sạc, đi quanh hành lang rồi quay lại. Hình ảnh cuối gần giống hình đầu, nhưng đường ước lượng cho biết robot còn cách điểm sạc một đoạn. Bạn phải xác định sai số tích lũy hay nhầm hành lang giống nhau.

## Trực giác

Nếu bạn ghi từng bước đi bằng ước lượng, mỗi bước chỉ lệch ít nhưng cả vòng có thể hở. Một mốc nhận ra khi quay lại giúp điều chỉnh đường đi. Mốc giống nhau ở hai nơi khác nhau có thể kéo cả đường về sai hướng.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Visual Odometry | Đo chuyển động từ ảnh | Ước lượng dịch chuyển liên tiếp rồi tích lũy thành quỹ đạo. | Ghép đặc trưng giữa hai khung. |
| Visual SLAM | Định vị và lập bản đồ đồng thời bằng ảnh | Duy trì cả tư thế và bản đồ, có thể định vị lại. | Robot dùng điểm góc trên bản đồ cũ. |
| Drift | Sai lệch tích lũy | Sai số lớn dần theo các bước nối. | Cộng nhiều sai số nhỏ tạo vòng hở. |
| Loop closure | Đóng vòng lặp | Nhận ra nơi cũ rồi thêm ràng buộc đã xác minh. | Khung cuối và đầu thấy cùng mốc 3D. |
| Pose graph | Đồ thị tư thế | Mỗi nút là một tư thế, mỗi cạnh là phép đo tương đối. | Cạnh thời gian và cạnh vòng lặp. |

### Từ track tới đồ thị

Một VO dựa trên đặc trưng có thể ghép hai ảnh rồi dùng E nếu là monocular, hoặc lấy điểm 3D từ depth và dùng PnP nếu là RGB-D. E chỉ cho hướng t. Để tích lũy quỹ đạo cần giữ thang đo nhất quán, ví dụ theo một bản đồ monocular đã khởi tạo hoặc dùng camera có độ sâu. Ký hiệu $T_{a\leftarrow b}$ là phép đưa điểm từ hệ b sang a. Để tích lũy tư thế camera trong thế giới, $T_{w\leftarrow k}=T_{w\leftarrow k-1}T_{k-1\leftarrow k}$. Nếu bộ giải trả $T_{k\leftarrow k-1}$, đảo chiều trước khi nhân. Ví dụ toàn bộ hệ 1D cùng hướng, camera ở x=2 m và di chuyển thêm 0,5 m, gốc k ánh xạ sang hệ trước thành +0,5 m, vị trí mới 2,5 m.

Một hệ SLAM có thể chọn khung mốc, duy trì điểm bản đồ, tìm lại vị trí khi mất theo dõi và thêm vòng lặp. Nhận dạng địa điểm chỉ đề xuất ứng viên. Dùng kiểm chứng hình học, chẳng hạn nhiều cặp 3D–2D và inlier phân bố đều, trước khi thêm cạnh. Cạnh sai có thể làm hỏng quỹ đạo. Tối ưu đồ thị phân bổ residual theo độ tin cậy. [ORB-SLAM3](https://arxiv.org/abs/2007.11898)

### Đọc lỗi

Closure gap là khoảng cách giữa hai đầu của đoạn được biết là trở về cùng vị trí. Sai lệch vị trí tuyệt đối sau khi đồng bộ và đưa về cùng hệ có thể tóm tắt bằng RMSE. Sai số tương đối đo sai lệch của chuyển động trên một khoảng theo thời gian hay độ dài. Ví dụ lỗi vị trí ở hai mốc là 0 và 0,2 m thì RMSE bằng $\sqrt{(0^2+0,2^2)/2}\approx0,141$ m. Bài chỉ dùng tịnh tiến 2D với cùng gốc, hướng và thang đã biết. Với dữ liệu thật, ghép timestamp, công bố kiểu căn chỉnh SE(3) hoặc Sim(3) phù hợp với cảm biến và báo riêng sai số quay nếu cần. [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

## Thực hành Colab

### Ô 1 – Nối các bước VO và đo vòng hở

Python chuẩn. Quỹ đạo chuẩn là hình vuông cạnh 1 m. Bốn bước mô phỏng có sai số x = +0,05 m mỗi bước. Không có ngẫu nhiên.

```python
from math import dist, sqrt


def integrate(deltas):
    path = [(0.0, 0.0)]
    for dx, dy in deltas:
        x, y = path[-1]
        path.append((x + dx, y + dy))
    return path


def position_rmse(reference, estimated):
    errors = [dist(a, b) for a, b in zip(reference, estimated, strict=True)]
    return sqrt(sum(error ** 2 for error in errors) / len(errors))


ideal = [(1, 0), (0, 1), (-1, 0), (0, -1)]
estimated = [(dx + 0.05, dy) for dx, dy in ideal]
before = integrate(estimated)
truth = integrate(ideal)
print(f"vòng hở {dist(before[0], before[-1]):.3f} m")
print(f"RMSE vị trí {position_rmse(truth, before):.3f} m")
```

```text
vòng hở 0.200 m
RMSE vị trí 0.122 m
```

### Ô 2 – Áp ràng buộc vòng lặp trong đồ thị 2D nhỏ

Chạy sau ô 1. Giả sử đã xác minh đầu và cuối cùng vị trí. Mỗi cạnh VO có trọng số bằng nhau. Để tối thiểu tổng bình phương chỉnh sửa, chia đều phần sai giữa bốn cạnh.

```python
def apply_loop(deltas, loop_translation):
    measured = integrate(deltas)[-1]
    changes = [(goal - old) / len(deltas)
               for goal, old in zip(loop_translation, measured)]
    # Dàn hiệu chỉnh đều vì các cạnh có độ tin cậy bằng nhau.
    return [(dx + changes[0], dy + changes[1]) for dx, dy in deltas]


after = integrate(apply_loop(estimated, (0, 0)))
false_after = integrate(apply_loop(estimated, (0, 0.4)))
for label, path in (("đúng", after), ("sai", false_after)):
    print(label, f"RMSE {position_rmse(truth, path):.3f} m",
          f"vòng hở {dist(path[0], path[-1]):.3f} m")
```

```text
đúng RMSE 0.000 m vòng hở 0.000 m
sai RMSE 0.245 m vòng hở 0.400 m
```

## Lỗi thường gặp

- Nhân pose theo thứ tự lấy từ tên tệp mà chưa kiểm tra hệ nguồn và hệ đích. Ghi chỉ số hệ trên từng T.
- Thêm vòng lặp từ ảnh nhìn giống nhau. Kiểm tra bằng hình học và độ phủ inlier.
- So quỹ đạo có timestamp hoặc thang khác nhau. Đồng bộ và công bố cách căn chỉnh trước khi tính sai số.

## Ứng dụng thực tế

- Điều hướng robot trong kho có hành lang lặp.
- Giữ hình ảo ổn định khi điện thoại đi quanh căn phòng.

## Tóm tắt

- VO nối chuyển động, SLAM duy trì quỹ đạo và bản đồ.
- Đóng vòng chỉ hữu ích nếu ràng buộc được kiểm chứng.
- Đo sai số sau khi thống nhất thời gian, hệ và thang phù hợp.

```text
Ảnh → theo dõi → pose liên tiếp → quỹ đạo
                 ↕ bản đồ ← kiểm tra vòng lặp → tối ưu
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** VO chủ yếu ước lượng gì?

- A. Chuyển động camera
- B. Nhãn ảnh
- C. Màu ống kính
- D. Kích thước file

**Câu 2.** SLAM bổ sung đầu ra nào bên cạnh tư thế?

- A. Seed
- B. Bản đồ
- C. Tên khung
- D. Độ dài file

**Câu 3.** Drift là gì?

- A. Số match bằng 0
- B. Thay cỡ ảnh
- C. Sai lệch tích lũy
- D. Mất kênh màu

**Câu 4.** Cạnh trong pose graph là gì?

- A. Nhãn lớp
- B. Pixel
- C. Mask
- D. Ràng buộc giữa hai tư thế

### Vận dụng

**Câu 5.** Bốn bước mỗi bước lệch +0,05 m theo x. Độ hở x?

- A. 0,20 m
- B. 0,05 m
- C. 0,25 m
- D. 4 m

**Câu 6.** Nối hai bước (1,0) và (0,1) trong cùng hệ. Điểm cuối?

- A. (1,0)
- B. (1,1)
- C. (0,1)
- D. (2,0)

**Câu 7.** Hai lỗi vị trí 0 và 0,2 m cho RMSE?

- A. 0,1
- B. 0,2
- C. Xấp xỉ 0,141
- D. 0,02

**Câu 8.** Bộ giải cho T_k←k−1, công thức cần T_k−1←k. Làm gì?

- A. Đổi tên biến
- B. Đổi dấu mọi phần tử ma trận
- C. Dùng y nguyên
- D. Nghịch đảo biến đổi

### Phân tích

**Câu 9.** Hai hành lang trông giống nhau. Xác nhận vòng lặp bằng gì?

- A. Nhiều ghép đúng hình học
- B. Tên tệp giống nhau
- C. Chỉ màu giống
- D. Vị trí pixel bất kỳ

**Câu 10.** Muốn so quỹ đạo từ hai đồng hồ khác nhau. Làm gì trước?

- A. Chia số frame cho hai
- B. Ghép thời gian và kiểm tra hệ quy chiếu
- C. Đổi màu ảnh
- D. Bỏ mọi frame cuối

## Bài tập thực hành

### Bài 1 – Cơ bản

Tạo drift +0,02 m theo y ở cả bốn bước. Tính độ hở trước và sau vòng lặp.

```python
changed = [(dx, dy + 0.02) for dx, dy in ideal]
# TODO: tính closure gap và thử apply_loop
```

### Bài 2 – Trung bình

Dùng groundtruth.txt của TUM RGB-D fr1/xyz. Trích quỹ đạo chuẩn, đo quãng đường và khoảng cách đầu–cuối. Ghi rõ đây là thống kê chuẩn để thiết kế bài đánh giá. [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

```python
from pathlib import Path
path = Path("groundtruth.txt")
# TODO: đọc timestamp và ba thành phần t rồi đo độ dài quỹ đạo
```

### Bài 3 – Thử thách

Thiết kế quỹ đạo có một vòng thật và một ứng viên vòng sai. Báo lỗi bước, lỗi vị trí và tác động của từng cạnh được thêm.

```python
loops = {"thật": [], "giả": []}
# TODO: tạo hai trường hợp và chấm trên cùng quỹ đạo
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| VO ước lượng gì? | Chuyển động camera theo chuỗi. |
| SLAM duy trì gì? | Bản đồ và tư thế. |
| Loop closure cần bằng chứng nào? | Nhận ra địa điểm và kiểm chứng hình học. |
| Drift là gì? | Sai số tích lũy. |
| Trước khi so quỹ đạo kiểm tra gì? | Timestamp, hệ và thang. |

## Đọc thêm và câu hỏi chuyển bài

Nếu đã có RGB và độ sâu theo pixel, chuyển chúng thành bản đồ 3D như thế nào? [Đám mây điểm và biểu diễn cảnh](bai_cv5.08_dam_may_diem_bieu_dien_canh.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. VO ước lượng chuyển động. Ba lựa chọn kia không là quỹ đạo.
2. **B**. SLAM duy trì bản đồ. C và D là metadata, A là trạng thái sinh số.
3. **C**. Drift tích lũy khi nối bước. Các lựa chọn khác là trạng thái đầu vào.
4. **D**. Cạnh mô tả phép đo tương đối. Ba dạng kia không nối pose.
5. **A**. 4×0,05=0,20. B đếm một bước, C nhân năm, D bỏ độ lệch.
6. **B**. Cộng tịnh tiến hai trục. A và C bỏ một bước, D cộng sai trục.
7. **C**. Căn trung bình bình phương. A lấy trung bình, B bỏ một điểm, D chưa lấy căn.
8. **D**. Nghịch đảo đổi hệ nguồn/đích. A và C giữ sai chiều, B không phải nghịch đảo.
9. **A**. Ghép hình học cho bằng chứng về cùng nơi. B, C, D thiếu ràng buộc.
10. **B**. Phải đối chiếu cùng thời điểm và hệ. A, C, D không giải quyết vấn đề.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Trước đóng vòng là 0,08 m. Sau đóng vòng gần 0 do mô phỏng đúng giả thiết chia đều.

```python
assert abs(dist((0, 0), integrate(changed)[-1]) - 0.08) < 1e-9
assert dist((0, 0), integrate(apply_loop(changed, (0, 0)))[-1]) < 1e-9
```

#### Bài 2 – Trung bình

Bỏ dòng rỗng hoặc bắt đầu #. Lấy các cột tx,ty,tz theo mét, sắp theo timestamp. Tổng khoảng cách giữa các mốc là độ dài rời rạc.

```python
poses = sorted(tuple(map(float, line.split()[:4]))
               for line in path.read_text().splitlines()
               if line.strip() and not line.lstrip().startswith("#"))
xyz = [row[1:] for row in poses]
print(sum(dist(a, b) for a, b in zip(xyz, xyz[1:])))
print(dist(xyz[0], xyz[-1]))
```

#### Bài 3 – Thử thách

Thử ba cấu hình gồm VO, chỉ vòng thật, và vòng có cạnh sai. Chấm cả lỗi tương đối trên mỗi bước và RMSE vị trí. Một cạnh sai có thể giảm độ hở ở một cặp nhưng tăng sai số toàn đường.
