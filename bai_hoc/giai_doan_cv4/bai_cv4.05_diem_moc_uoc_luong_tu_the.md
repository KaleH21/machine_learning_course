# Bài CV4.5 – Điểm mốc và ước lượng tư thế

> **CV4 · 2 buổi** · Buổi 1 giải mã tọa độ và bản đồ nhiệt. Buổi 2 tính PCK, OKS và tách nhóm bị che.

## Mục tiêu bài học

Sau bài này bạn có thể:

- So đầu ra tọa độ trực tiếp và bản đồ nhiệt.
- Đưa điểm từ lưới đầu ra về tọa độ ảnh.
- Chấm PCK và OKS theo quy ước điểm nhìn thấy, bị che và thiếu nhãn.

## Ôn nhanh kiến thức cần có

CV1.5 đổi hệ tọa độ. CV2.1 đọc shape tensor. CV4.2 loại nhãn bỏ qua khi tính metric.

## Mở đầu

Đo góc khuỷu tay trong video tập luyện chỉ cần vai, khuỷu và cổ tay. Nếu cổ tay khuất sau thân, hệ thống có thể đoán vị trí nhưng cần đánh dấu độ tin cậy để người dùng biết khi nào phép đo dễ sai.

## Trực giác

Tọa độ trực tiếp giống việc đánh dấu một chấm trên bản đồ. Bản đồ nhiệt giống việc tô đậm nhiều chỗ có khả năng xảy ra, sau đó chọn vị trí đậm nhất. Hai vị trí gần như cùng sáng cho thấy việc chọn một điểm có thể làm mất thông tin.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Keypoint | Điểm mốc | Vị trí có tên trong một mẫu hình. | Cổ tay trái. |
| Coordinate regression | Hồi quy tọa độ | Đầu ra trực tiếp cặp x, y mỗi điểm. | Hai số thực trong crop. |
| Heatmap | Bản đồ nhiệt | Lưới điểm số vị trí cho mỗi mốc. | Đỉnh ở cột 2, hàng 1. |
| Visibility | Trạng thái nhìn thấy | Cờ cho biết điểm có nhãn và có nhìn thấy hay không. | COCO v = 1 khi bị che nhưng có tọa độ. |
| Percentage of Correct Keypoints | Tỷ lệ điểm mốc đúng | Tỷ phần điểm nằm trong ngưỡng lỗi đã chuẩn hóa. | Chấm trong bán kính 10% kích thước vật. |
| Object Keypoint Similarity | Độ tương đồng điểm mốc | Trung bình mức gần nhau có tính đến kích thước vật và loại mốc. | Sai 5 pixel nặng hơn với người nhỏ. |

### Hai biểu diễn

Với K mốc, hồi quy thường trả [N, K, 2] và có thể thêm kênh tin cậy. Bản đồ nhiệt [N, K, h, w] giữ phân bố vị trí chi tiết hơn và tốn bộ nhớ hơn. Argmax trên lưới cho chỉ số hàng r, cột c. Ví dụ dùng tâm ô theo tọa độ biên crop. Nếu ô rộng và cao 4 pixel, tâm ô (c, r) = (2, 1) là (x, y) = ((2 + 0,5) × 4, (1 + 0,5) × 4) = (10, 6). Với gốc crop (100, 50) và không resize thêm, điểm ảnh gốc là (110, 56). Khi crop bị resize hoặc xoay, đảo toàn bộ phép biến đổi để đưa điểm về ảnh gốc. Sai số lượng tử hóa khi dùng tâm ô có thể tới nửa ô trên mỗi trục.

### Chấm điểm có nhãn

Với COCO, v = 0 nghĩa là thiếu tọa độ có nhãn, v = 1 là có tọa độ nhưng bị che, v = 2 là có tọa độ và thấy rõ. Có thể huấn luyện trên v > 0 bằng cách lọc loss, sau đó báo riêng hai nhóm v = 1 và v = 2. Với điểm bị che, độ tin cậy là đầu ra riêng; cờ chuẩn chỉ dùng khi học và chấm. [Tổng quan COCO Keypoints](https://presentations.cocodataset.org/ECCV18/COCO18-Keypoints-Overview.pdf)

PCK được tính bằng số điểm hợp lệ có d / s ≤ t chia số điểm hợp lệ. d là khoảng cách Euclid giữa dự đoán và nhãn tính bằng pixel, s là kích thước chuẩn hóa tính bằng pixel và t là ngưỡng không đơn vị. Bài dùng cạnh dài của hộp cho s. Ví dụ lệch (3, 4) cho d = 5 pixel. Với s = 50 pixel và t = 0,1, d/s = 0,10 nên điểm được tính đúng. Khi công bố PCK, ghi rõ cách lấy s, ngưỡng và chính sách v.

OKS lấy trung bình exp(−dᵢ² / (2Aκᵢ²)) trên các điểm có vᵢ > 0. i là chỉ số mốc, dᵢ tính bằng pixel, A là diện tích chuẩn của vật tính bằng pixel vuông, κᵢ là hệ số dung sai không đơn vị riêng của mốc. Trong bộ chấm COCO, κ tương ứng 2 lần sigma trong mã. Ví dụ d = 5, A = 100 và κ = 0,5 cho exp(−25/50) ≈ 0,607. OKS nằm trong [0, 1]. Công thức minh họa giới hạn ở vật có điểm được gán nhãn, trong khi bộ chấm chuẩn còn xử lý các trường hợp đặc biệt. [COCO API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

## Thực hành Colab

### Ô 1 – Giải mã đỉnh và so tọa độ trực tiếp

Chạy độc lập. Bản đồ nhiệt tự tạo có hai hàng, ba cột. Dùng ô dài 4 pixel và gốc crop (100, 50).

```python
heatmap = [[0.1, 0.2, 0.0], [0.0, 0.3, 0.9]]
candidates = [(score, x, y) for y, row in enumerate(heatmap)
              for x, score in enumerate(row)]
_, column, row = max(candidates)
# Tâm ô được đo từ góc trên trái của crop.
decoded = (100 + (column + 0.5) * 4, 50 + (row + 0.5) * 4)
direct = (110.5, 56.25)
print(decoded, direct)
```

```text
(110.0, 56.0) (110.5, 56.25)
```

### Ô 2 – Chấm theo nhóm nhìn thấy

Chạy độc lập. Dữ liệu giả lập có ba điểm. Ví dụ dùng cùng hệ số dung sai minh họa. Điểm ẩn v = 0 có tọa độ giữ chỗ.

```python
from math import dist, exp


def pose_scores(truth, pred, visibility, scale, area, kappas,
                threshold=0.1, only=None):
    hits, similarities = [], []
    for a, b, v, k in zip(truth, pred, visibility, kappas, strict=True):
        if v == 0 or (only is not None and v != only):
            continue
        error = dist(a, b)
        hits.append(error / scale <= threshold)
        similarities.append(exp(-error ** 2 / (2 * area * k ** 2)))
    if not hits:
        return 0, None, None
    return len(hits), sum(hits) / len(hits), sum(similarities) / len(hits)


truth = [(10, 10), (20, 20), (0, 0)]
pred = [(13, 14), (30, 20), (99, 99)]
visibility = [2, 1, 0]
params = dict(scale=50, area=100, kappas=[0.5] * 3)
for group in (None, 2, 1):
    count, pck, oks = pose_scores(truth, pred, visibility,
                                  only=group, **params)
    print(group, count, f"{pck:.3f}", f"{oks:.3f}")
```

```text
None 2 0.500 0.371
2 1 1.000 0.607
1 1 0.000 0.135
```

## Lỗi thường gặp

- Dùng điểm (0, 0) giữ chỗ để tính lỗi. Lọc v = 0 trước khi tính.
- So tọa độ crop với nhãn ảnh gốc. Chuyển hai đầu về cùng hệ tọa độ.
- Báo PCK chung khi nhóm bị che có ít mẫu. In số mốc và điểm riêng cho từng nhóm.

## Ứng dụng thực tế

- Theo dõi góc khớp trong video thể thao.
- Định vị góc liên kết khi kiểm tra lắp ráp.

## Tóm tắt

- Tọa độ trực tiếp gọn, bản đồ nhiệt giữ nhiều thông tin vị trí.
- Đảo biến đổi crop trước khi chấm.
- Chuẩn hóa sai số và báo riêng các nhóm theo visibility.

```text
Ảnh → tọa độ hoặc heatmap → giải mã → về ảnh gốc → PCK và OKS
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Heatmap K điểm có bao nhiêu kênh mốc?

- A. 1
- B. 2
- C. K
- D. K × N

**Câu 2.** COCO v = 0 là gì?

- A. Thấy rõ
- B. Bị che nhưng có tọa độ
- C. Dự đoán đúng
- D. Thiếu tọa độ có nhãn

**Câu 3.** PCK chuẩn hóa khoảng cách bằng gì?

- A. Số kênh
- B. Kích thước tham chiếu
- C. Số ảnh
- D. Màu nền

**Câu 4.** OKS dùng dung sai theo gì?

- A. Loại mốc
- B. Tên file
- C. Tốc độ huấn luyện
- D. Trục batch

### Vận dụng

**Câu 5.** Đỉnh ở cột 2, hàng 1, ô 4 pixel. Tâm trong crop?

- A. (8,4)
- B. (6,10)
- C. (10,6)
- D. (12,8)

**Câu 6.** Lệch (3,4), scale 50. Sai số chuẩn hóa?

- A. 0,1
- B. 0,5
- C. 5
- D. 50

**Câu 7.** Hai điểm hợp lệ có một điểm trong ngưỡng. PCK?

- A. 0
- B. 1
- C. 2
- D. 0,5

**Câu 8.** Gốc crop (100,50), điểm crop (10,6), cùng tỉ lệ. Điểm ảnh?

- A. (10,6)
- B. (110,56)
- C. (90,44)
- D. (56,110)

### Phân tích

**Câu 9.** Hai đỉnh điểm số gần nhau. Đầu ra nào còn thể hiện cả hai?

- A. Tọa độ argmax
- B. ID ảnh
- C. Heatmap
- D. PCK

**Câu 10.** Một mốc có d/s = 0,10 đúng bằng t = 0,10. Quy tắc bài chấm thế nào?

- A. Đúng
- B. Sai
- C. Bỏ qua
- D. Luôn đạt OKS 1

## Bài tập thực hành

### Bài 1 – Cơ bản

Đổi dự đoán điểm bị che từ (30,20) thành (25,20) và kiểm tra PCK.

```python
adjusted = pred.copy()
# TODO: thay điểm thứ hai của adjusted và gọi pose_scores
```

### Bài 2 – Trung bình

Dùng COCO person keypoints val2017, giải nén annotations. Tạo bộ dự đoán giả lập bằng cách cộng 5 pixel vào trục x. So PCK theo v = 1 và v = 2, ghi rõ đây là thử bộ chấm. [COCO Downloads](https://cocodataset.org/#download)

```python
import json
from pathlib import Path

source = Path("annotations/person_keypoints_val2017.json")
annotations = json.loads(source.read_text(encoding="utf-8"))["annotations"]
# TODO: gộp PCK của bộ dự đoán lệch 5 pixel theo trạng thái v
```

### Bài 3 – Thử thách

So biểu diễn điểm trực tiếp và heatmap ở hai độ phân giải. Tiêu chí gồm cùng bộ mốc, sai số pixel và một trường hợp lượng tử hóa làm đổi kết quả PCK.

```python
points = [(3, 3), (6, 1), (7, 9)]
for cell_width in (2, 4):
    # TODO: đưa điểm về tâm ô rồi tính sai số pixel và PCK
    pass
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Shape heatmap? | [N, K, h, w]. |
| v = 1 trong COCO? | Bị che, có tọa độ. |
| Cách chuẩn hóa PCK? | Chia lỗi pixel cho kích thước chuẩn. |
| OKS có dung sai riêng không? | Có, theo mốc. |
| Sau giải mã crop cần gì? | Đổi về tọa độ ảnh gốc. |

## Đọc thêm và câu hỏi chuyển bài

Nếu cần diện tích vật và hai vật chạm nhau, ta đo từ mask và tách đường biên thế nào? Tiếp tục ở [CV4.6](bai_cv4.06_do_hinh_dang_tu_mat_na.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **C**. Một kênh cho mỗi mốc. Các lựa chọn còn lại nhầm số tọa độ hoặc batch.
2. **D**. v = 0 là chưa gán nhãn. A là v = 2, B là v = 1, C là kết quả chấm.
3. **B**. Thang tham chiếu theo pixel giúp so vật lớn nhỏ. Các mục còn lại không phải độ dài.
4. **A**. Mỗi mốc có dung sai. B, C, D không định nghĩa mức lệch chấp nhận.
5. **C**. Cộng nửa ô theo cả hai trục. A và D là góc, B đảo trục.
6. **A**. Khoảng cách 5 chia 50. B chia sai, C là pixel và D là scale.
7. **D**. Một lượt đúng trên hai lượt. A và B ứng với số lượt khác, C là mẫu số.
8. **B**. Cộng gốc x và y. A bỏ gốc, C trừ sai chiều, D đảo trục.
9. **C**. Heatmap giữ phân bố. Argmax chỉ trả một điểm, ID và PCK không chứa hai đỉnh.
10. **A**. Bài dùng ≤ nên tính đúng. B dùng ngưỡng nghiêm, C phụ thuộc cờ v, D đòi d = 0.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Hai mốc có d = 5 và được tính đúng.

```python
adjusted = [pred[0], (25, 20), pred[2]]
assert pose_scores(truth, adjusted, visibility, **params)[1] == 1
```

#### Bài 2 – Trung bình

Cộng số lượt đúng và số điểm hợp lệ theo nhóm. Cạnh dài hộp là scale của mỗi người.

```python
import json
from pathlib import Path

source = Path("annotations/person_keypoints_val2017.json")
counts = {1: [0, 0], 2: [0, 0]}
for ann in json.loads(source.read_text(encoding="utf-8"))["annotations"]:
    scale = max(ann["bbox"][2:])
    if ann["iscrowd"] or scale <= 0:
        continue
    values = ann["keypoints"]
    for v in values[2::3]:
        if v in counts:
            counts[v][0] += int(5 / scale <= 0.1)
            counts[v][1] += 1
print({v: hit / n for v, (hit, n) in counts.items() if n})
```

#### Bài 3 – Thử thách

Dùng cùng tọa độ gốc và làm tròn về tâm ô ở mỗi lưới. Với điểm (3,3), lưới ô 4 chọn (2,2), lưới ô 2 chọn (3,3). Với ngưỡng 1 pixel, cấu hình thứ nhất sai và thứ hai đúng.
