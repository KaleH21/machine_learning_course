# Bài CV3.7 – Họ kiến trúc detector

> **CV3 · 2 buổi** · Buổi 1 lần theo đường đi của một hộp dự đoán. Buổi 2 so cách chọn hộp trên cùng một ảnh giả lập.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Giải thích Faster R-CNN tạo vùng đề xuất và tinh chỉnh chúng như thế nào.
- So đầu ra dày đặc của RetinaNet và YOLO với các truy vấn của DETR.
- Phân biệt việc gán dự đoán lúc huấn luyện với việc chọn hộp lúc suy luận.
- Thiết kế phép so sánh bốn detector trên cùng tập ảnh và điều kiện chạy.

## Ôn nhanh kiến thức cần có

CV2.1 đọc bản đồ đặc trưng của CNN. CV3.1 tính IoU và CV3.2 dùng NMS, AP. CV3.3 đọc dự đoán YOLO. Bài 3.12 giới thiệu attention.

## Mở đầu

Một camera trên băng chuyền chụp hai nắp chai nằm gần nhau. Có hệ thống xem đi xem lại một vùng trước khi đặt hộp. Có hệ thống cho nhiều vị trí trên ảnh dự đoán đồng thời. Cũng có hệ thống phát một số suất dự đoán rồi học để mỗi suất phụ trách một vật. Nếu cả ba đều xuất hộp và nhãn, bạn sẽ tìm lỗi ở đâu khi một nắp bị biến mất?

## Trực giác

Hãy tưởng tượng ba nhóm kiểm hàng. Nhóm thứ nhất khoanh những vùng đáng chú ý rồi chuyển từng vùng cho người kiểm kỹ. Nhóm thứ hai chia bàn thành nhiều ô, mỗi người nhìn phần của mình và cùng báo cáo. Người tổng hợp gộp các báo cáo trùng. Nhóm thứ ba giao cho mỗi người một phiếu có thể ghi một món hoặc để trống. Khi tập dượt, người hướng dẫn chỉ chấp nhận một phiếu cho mỗi món để cả nhóm học cách chia việc.

## Lý thuyết chi tiết

### Thuật ngữ

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Region proposal | Vùng đề xuất | Hộp sơ bộ được chuyển đến bước xem xét tiếp. | Vùng quanh một nắp xanh chưa có nhãn lớp. |
| Region Proposal Network (RPN) | Mạng đề xuất vùng | Mạng dự đoán hộp sơ bộ và điểm có vật từ đặc trưng ảnh. | Vùng có nắp nhận điểm cao hơn vùng nền trống. |
| Two-stage detector | Bộ phát hiện hai giai đoạn | Mô hình sinh vùng rồi dự đoán chi tiết trên các vùng được giữ. | Faster R-CNN. |
| One-stage detector | Bộ phát hiện một giai đoạn | Mô hình sinh trực tiếp hộp và điểm lớp từ đặc trưng trên ảnh. | RetinaNet và các bản YOLO thông dụng. |
| Anchor box | Hộp neo | Hộp mẫu mà mô hình có thể dự đoán độ dịch và độ đổi kích thước. | Neo vuông cho vật gần tròn. |
| Focal loss | Hàm mất mát tập trung | Hàm giảm trọng số của mẫu đã được phân loại dễ dàng. | Nền hiển nhiên đóng góp ít hơn nền dễ nhầm với nắp. |
| Object query | Truy vấn đối tượng | Vị trí dự đoán học được, đọc đặc trưng ảnh để trả một hộp và điểm lớp. | Một truy vấn trả nắp xanh, truy vấn khác trả lớp không có vật. |
| Bipartite matching | Ghép cặp hai phía | Phép ghép một đối một giữa hai tập theo chi phí. | Hai nhãn chuẩn được ghép với hai truy vấn khác nhau trong DETR. |

### Hộp được sinh và chọn ở đâu?

| Họ mô hình | Sinh ứng viên | Chọn đầu ra khi suy luận |
|---|---|---|
| Faster R-CNN | RPN tạo đề xuất từ đặc trưng chung. Đầu dự đoán theo vùng phân lớp và tinh chỉnh tọa độ. | RPN thường lọc trùng trước khi chuyển vùng. Đầu theo vùng tiếp tục chọn theo điểm và NMS. |
| RetinaNet | Các đầu phân lớp và hồi quy chạy trên nhiều mức đặc trưng, dựa trên hộp neo. | Lọc ứng viên theo điểm rồi dùng NMS. Focal loss được dùng khi huấn luyện. |
| YOLO | Một lượt mạng sinh dự đoán trực tiếp. Cơ chế neo và cách biểu diễn hộp thay đổi theo phiên bản. | Bản đã dùng ở CV3.3 áp dụng lọc điểm và NMS. Ghi rõ phiên bản khi so sánh. |
| DETR gốc | Bộ giải mã transformer dùng số truy vấn cố định và có lớp không có vật. | Đọc lớp và hộp của từng truy vấn. Có thể lọc theo điểm phục vụ ứng dụng. DETR gốc không cần bước NMS. |

Ở Faster R-CNN, nếu RPN đã bỏ hết vùng quanh chiếc nắp thứ hai thì bước phân lớp phía sau không có vùng tương ứng để sửa. Ở RetinaNet, số nền thường lớn vì dự đoán dày đặc. YOLO là một họ mô hình, vì vậy đọc đúng cấu hình trước khi suy luận về neo. Ở DETR gốc, khi huấn luyện, chi phí ghép xét lớp và độ khớp hộp. Mỗi vật chuẩn ghép với một truy vấn riêng; các truy vấn dư được dạy trả lớp không có vật. Khi suy luận, chỉ có ảnh đầu vào nên bước ghép với nhãn chuẩn không chạy. [Faster R-CNN](https://arxiv.org/abs/1506.01497) · [RetinaNet](https://arxiv.org/abs/1708.02002) · [YOLO gốc](https://arxiv.org/abs/1506.02640) · [DETR](https://arxiv.org/abs/2005.12872)

```text
Ảnh → đặc trưng → vùng đề xuất → đầu theo vùng → hộp
Ảnh → đặc trưng → dự đoán dày đặc → lọc       → hộp
Ảnh → đặc trưng → truy vấn → lớp và hộp        → hộp
```

### Tính tay một phép ghép

Gọi $C_{ij}$ là chi phí không có đơn vị của truy vấn $i$ khi ghép với vật chuẩn $j$. Mỗi vật cần đúng một truy vấn khác nhau. Tổng chi phí là tổng của các ô được chọn. Dùng số giả lập để nhìn cơ chế ghép.

| Truy vấn | Nắp trái | Nắp phải |
|---|---:|---:|
| Q1 | 1 | 2 |
| Q2 | 2 | 8 |
| Q3 | 9 | 7 |

Nếu chọn Q1 cho trái vì ô đó rẻ nhất, lựa chọn tốt nhất còn lại cho phải là Q3, tổng $1+7=8$. Ghép Q2 cho trái và Q1 cho phải có tổng $2+2=4$, nhỏ nhất bảng. Q3 dư. Trong mô hình, hàm chi phí được tính từ dự đoán và nhãn. Bảng trên chỉ minh họa tối ưu tổng.

## Thực hành Colab

Chạy ba ô theo thứ tự. Dữ liệu hộp và điểm đều giả lập, cố định, chỉ để quan sát cách chọn đầu ra. Tọa độ dùng `xyxy` và đơn vị pixel. Các ô dùng thư viện chuẩn Python.

### Ô 1 – Tạo ảnh bằng tọa độ và lọc dự đoán dày đặc

Đầu vào có bốn dòng `(tên, hộp, điểm)` và hai vật cùng lớp. In tên ứng viên qua ngưỡng điểm và qua NMS.

```python
def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def nms(rows, limit=0.5):
    kept = []
    for row in sorted(rows, key=lambda r: -r[2]):
        # So với các hộp cùng lớp đã giữ.
        if all(iou(row[1], old[1]) <= limit for old in kept):
            kept.append(row)
    return kept


dense = [
    ('A', (0, 0, 20, 20), 0.92),
    ('A2', (2, 0, 22, 20), 0.84),
    ('B', (16, 0, 36, 20), 0.75),
    ('C', (42, 0, 52, 10), 0.20),
]
filtered = [row for row in dense if row[2] >= 0.5]
print([row[0] for row in filtered])
print([row[0] for row in nms(filtered)])
```

```text
['A', 'A2', 'B']
['A', 'B']
```

### Ô 2 – Đổi ngân sách vùng đề xuất

Sau Ô 1, coi `dense` là các vùng sơ bộ đã sắp theo điểm và áp dụng NMS. Mỗi vùng giữ lại nhận một điểm mới từ đầu theo vùng. In kết quả với hai ngân sách.

```python
refined_scores = {'A': 0.87, 'B': 0.79, 'C': 0.15}
proposals = nms(dense)

for budget in (1, 2):
    selected = proposals[:budget]
    # Đầu theo vùng chỉ nhận những ứng viên còn lại.
    refined = [(name, box, refined_scores[name])
               for name, box, _ in selected]
    final = nms([row for row in refined if row[2] >= 0.5])
    print(budget, [row[0] for row in final])
```

```text
1 ['A']
2 ['A', 'B']
```

### Ô 3 – Ghép truy vấn lúc học và đọc đầu ra lúc chạy

Sau Ô 2. Đầu vào là bảng chi phí kích thước `(3, 2)` và ba dòng xác suất lớp giả lập. Duyệt các cách ghép vì bảng rất nhỏ.

```python
from itertools import permutations

cost = [(1, 2), (2, 8), (9, 7)]
pairs = list(permutations(range(len(cost)), 2))
left, right = min(pairs, key=lambda pair: cost[pair[0]][0]
                  + cost[pair[1]][1])
print('Ghép:', left + 1, right + 1, cost[left][0] + cost[right][1])

# Hai cột là xác suất nắp và xác suất không có vật.
class_probs = [(0.90, 0.10), (0.80, 0.20), (0.08, 0.92)]
active = [i for i, (cap, empty) in enumerate(class_probs, start=1)
          if cap > empty and cap >= 0.5]
print('Truy vấn xuất hộp:', active)
```

```text
Ghép: 2 1 4
Truy vấn xuất hộp: [1, 2]
```

Đầu ra trùng tên ở Ô 1 và Ô 2 không cho biết tốc độ hay AP của các mô hình thật. Để đo, dùng cùng ảnh, cấu hình kích thước, phần cứng, batch và cách tính thời gian. Báo AP trên cùng tập nhãn, ngưỡng IoU chấm, độ trễ trung vị sau lượt làm nóng và công đoạn được tính vào thời gian. Nếu đổi trọng số hoặc kích thước ảnh, ghi từng cấu hình.

## Lỗi thường gặp

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Detector hai giai đoạn luôn bỏ một vùng nhỏ | Đo xem vùng đó có đề xuất đủ IoU trước khi kiểm tra đầu phân lớp. |
| NMS loại một hộp đúng trong cảnh đông | Kiểm tra IoU giữa hai hộp đúng và thử ngưỡng trên tập validation. |
| Cố dùng nhãn chuẩn trong hàm suy luận DETR | Tách hàm huấn luyện có ghép mục tiêu và hàm suy luận chỉ đọc ảnh. |
| So độ trễ CPU của một mô hình với GPU của mô hình khác | Đo lại trên cùng thiết bị và ghi rõ phần tiền xử lý, suy luận, hậu xử lý. |

## Ứng dụng trong thực tế

- Kiểm hàng trên băng chuyền cần quyết định trước khi vật đi hết vùng camera. Đo độ trễ theo ảnh và recall riêng cho lỗi nhỏ.
- Kiểm kê cây con bằng ảnh trên cao cần so AP theo kích thước và xem hộp của hai cây gần nhau có bị gộp.
- Phát hiện người trong video đếm lưu lượng cần đo lỗi trong cảnh đông trước khi chọn detector cho tracker.

## Tóm tắt

- Faster R-CNN tinh chỉnh những vùng bước trước giữ lại.
- RetinaNet và YOLO sinh nhiều ứng viên trực tiếp. Focal loss của RetinaNet tác động khi huấn luyện.
- DETR gốc học ghép duy nhất theo vật và đọc trực tiếp đầu ra truy vấn khi suy luận.
- So mô hình trên cùng quy trình đo trước khi kết luận.

```text
Detector → nguồn ứng viên → cách học → cách chọn hộp → phép đo
```

## Trắc nghiệm

### Nhớ và hiểu

1. RPN cho đầu theo vùng dữ liệu gì? A. Mặt nạ. B. Vùng đề xuất. C. ID video. D. Nhãn chuẩn.
2. RetinaNet giảm ảnh hưởng của mẫu dễ bằng gì? A. Hungarian. B. Kalman. C. Focal loss. D. Letterbox.
3. Một truy vấn dư trong huấn luyện DETR gốc được dạy trả gì? A. Không có vật. B. ID gần nhất. C. Mọi lớp. D. Tọa độ chuẩn bất kỳ.
4. Số giai đoạn ở đây mô tả gì? A. Số epoch. B. FPS. C. Số lớp. D. Cách tạo và xử lý ứng viên.

### Vận dụng

5. Tăng `budget` từ 1 lên 2 ở Ô 2 làm gì? A. Thêm B. B. Bỏ A. C. Thêm C. D. Không đổi.
6. Nếu đặt ngưỡng điểm 0,9 ở Ô 1, hộp nào qua? A. B. B. A và A2. C. A. D. C.
7. Bảng chi phí có Q1 `(1, 2)` và Q2 `(2, 8)`. Ghép tốt nhất có tổng nào? A. 9. B. 8. C. 2. D. 4.
8. Hai dự đoán đúng cùng lớp có IoU 0,65 và điểm khác nhau. NMS ngưỡng 0,5 làm gì? A. Giữ cả hai. B. Bỏ hộp điểm thấp. C. Bỏ cả hai. D. Đổi lớp một hộp.

### Phân tích

9. Một vùng đúng đã bị cắt khỏi danh sách RPN. Kiểm tra đầu tiên là gì? A. Thay bảng tên lớp. B. Tăng FPS. C. Kiểm tra IoU của đề xuất trước/sau cắt. D. Đổi tên ID.
10. Hai mô hình có AP bằng nhau trên cùng ảnh nhưng mới đo một ảnh mỗi mô hình ở hai GPU khác nhau. Bước tiếp theo? A. Chốt mô hình nhanh hơn. B. So số epoch. C. Đổi tập ảnh cho một mô hình. D. Đo lại nhiều ảnh trên cùng GPU.

## Thực hành

### Bài 1 – Cơ bản

Dùng `iou` của Ô 1 để đo A với A2. Áp dụng lại NMS ở hai mức 0,5 và 0,9. Gợi ý đọc các tên in ra, rồi đối chiếu IoU.

```python
box_a, box_a2 = dense[0][1], dense[1][1]
# TODO: in IoU của hai hộp.
for limit in (0.5, 0.9):
    # TODO: in tên các hộp NMS giữ lại.
    pass
```

### Bài 2 – Trung bình

Tải gói `MOT17Labels.zip` và giải nén vào thư mục `MOT17Labels/`. Dùng hai tệp `det/det.txt` của `MOT17-02-FRCNN` và `MOT17-02-DPM`. Đếm số ứng viên của frame 1 và tính trung vị số ứng viên trên các frame có dự đoán trong 30 frame đầu. Gợi ý cột đầu là frame. Đọc tên detector từ tên chuỗi và ghi việc dùng dự đoán công khai, vì không quan sát được từng bước bên trong mô hình từ các tệp này. [Gói nhãn MOT17](https://motchallenge.net/data/MOT17/)

```python
from pathlib import Path

root = Path('MOT17Labels')
for source in ('FRCNN', 'DPM'):
    path = root / 'train' / f'MOT17-02-{source}' / 'det' / 'det.txt'
    # TODO: đếm theo frame và in hai thống kê.
```

### Bài 3 – Thử thách

Tạo một cảnh dự đoán dày đặc có hai hộp đúng chồng nhau và một hộp lặp. Tiêu chí tự chấm là báo cả một cấu hình làm mất vật thật và một cấu hình giữ hộp lặp, kèm IoU xác minh từng ca.

```python
scene = []  # TODO: thêm ba dòng (tên, hộp, điểm).
for limit in (0.5, 0.95):
    # TODO: đo IoU và đối chiếu các hộp NMS giữ lại.
    pass
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| RPN đề xuất gì? | Các vùng sơ bộ có khả năng chứa vật. |
| Dự đoán dày đặc dễ gặp gì? | Nhiều nền và nhiều hộp chồng quanh một vật. |
| Focal loss dùng khi nào? | Khi tính mất mát phân lớp lúc huấn luyện. |
| Truy vấn dư trong DETR học lớp nào? | Lớp không có vật. |
| Ngân sách vùng quá thấp ảnh hưởng gì? | Có thể bỏ vật trước đầu dự đoán theo vùng. |

## Đọc thêm

Trong CV3.8, ta xem detector quyết định ứng viên nào là mẫu dương và dùng mất mát gì khi hộp bị lệch.

## 🔒 Đáp án và lời giải

1. **B.** RPN chuyển vùng đề xuất. A là đầu ra phân đoạn, C thuộc tracker, D dùng làm mục tiêu huấn luyện.
2. **C.** Focal loss giảm trọng số mẫu dễ. A ghép cặp, B dự đoán trạng thái, D đổi kích thước ảnh có đệm.
3. **A.** Các truy vấn dư học lớp không có vật. B, C và D đều gán mục tiêu khác quy ước này.
4. **D.** Đếm giai đoạn xử lý ứng viên. A, B và C lần lượt là thời lượng huấn luyện, tần suất và số nhãn.
5. **A.** Thêm vùng thứ hai B. B sai vì A vẫn đứng đầu, C sai vì vùng C xếp sau, D sai vì đầu ra tăng.
6. **C.** A có điểm 0,92. B, A2 và C lần lượt có 0,75, 0,84 và 0,20 nên các lựa chọn còn lại sai.
7. **D.** Ghép chéo có tổng 4. A là tổng cách ghép còn lại, B là một ô, C là một ô khác.
8. **B.** IoU vượt ngưỡng nên hộp điểm thấp bị loại. A cần IoU đủ thấp, C loại thừa, D không phải tác dụng của NMS.
9. **C.** So hai danh sách tìm đúng bước mất vùng. A không kiểm vùng, B và D thuộc xử lý video.
10. **D.** Cần phép đo lặp cùng phần cứng. A kết luận từ phép đo thiếu đối chứng, B đo đại lượng khác, C phá chuẩn so ảnh.

### Lời giải thực hành

- **Bài 1.** `iou(dense[0][1], dense[1][1])` bằng khoảng 0,818. `nms(filtered, 0.5)` giữ A, B. `nms(filtered, 0.9)` giữ A, A2, B.
- **Bài 2.** Giải nén gói vào `MOT17Labels/`. Dùng `Counter(int(row.split(',')[0]) for row in path.read_text().splitlines() if row.strip())`. In `counts[1]` và `statistics.median(n for f, n in counts.items() if 1 <= f <= 30)` nếu có frame thỏa điều kiện. FRCNN có 13 hộp ở frame 1, trung vị 15. DPM có 12 hộp ở frame 1, trung vị 13.
- **Bài 3.** A `(0,0,20,20)`, bản lặp `(1,0,21,20)`, B `(5,0,25,20)`, điểm lần lượt 0,95, 0,90, 0,85. IoU với A lần lượt khoảng 0,905 và 0,600. Ngưỡng 0,5 bỏ B. Ngưỡng 0,95 giữ bản lặp.
