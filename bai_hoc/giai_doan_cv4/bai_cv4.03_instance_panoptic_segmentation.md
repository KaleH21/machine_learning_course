# Bài CV4.3 – Instance segmentation và panoptic segmentation

> **CV4 · 2 buổi** · Buổi 1 đọc đầu ra Mask R-CNN. Buổi 2 so cách ghép mặt nạ trong mask AP và PQ.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Phân biệt lớp pixel với ID từng vật và bản đồ panoptic.
- Theo dõi nhánh mặt nạ của Mask R-CNN.
- Ghép vùng bằng mask IoU và đọc mask AP, PQ.

## Ôn nhanh kiến thức cần có

CV3.1–CV3.2 giới thiệu IoU và AP. CV4.1 gán lớp theo pixel. CV4.2 tính giao và hợp mask.

## Mở đầu

Trong ảnh kho, hai kiện hàng chạm nhau trước một vạch sơn. Người kiểm kê muốn đếm đúng hai kiện. Người lập bản đồ kho còn muốn biết phần sàn và vạch sơn. Một đầu ra phải giữ được cả số kiện và các vùng mặt sàn.

## Trực giác

Tô cùng màu cho mọi kiện giúp nhận ra khu vực có hàng. Dán thêm số lên từng kiện giúp kiểm kê. Khi hoàn thành bản đồ mặt sàn, mỗi vị trí chỉ được thuộc một vùng trong bản vẽ cuối.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Instance segmentation | Phân đoạn từng cá thể | Trả lớp, điểm và mặt nạ theo vật. | Hai kiện là hai mask. |
| Thing | Vật đếm được | Đối tượng có danh tính riêng trong ảnh. | Kiện hàng số 2. |
| Stuff | Vùng vật liệu hoặc nền | Lớp thường được chấm theo vùng thay vì từng cá thể. | Sàn kho. |
| Panoptic segmentation | Phân đoạn toàn cảnh | Gán lớp và mã vùng nhất quán cho toàn cảnh theo quy ước void. | Một pixel chỉ thuộc một kiện hoặc một vùng sàn. |
| RoIAlign | Căn chỉnh vùng quan tâm | Lấy đặc trưng tại tọa độ phân số bằng nội suy. | Giữ mép hộp tại x = 5,5. |
| Panoptic Quality | Chất lượng phân đoạn toàn cảnh | Kết hợp độ khớp vùng với chất lượng nhận dạng vùng. | Vùng đúng nhưng biên lệch làm PQ giảm. |

### Mask R-CNN đọc từ trái sang phải

Backbone tạo đặc trưng. Region Proposal Network (mạng đề xuất vùng) ước lượng các vùng có vật. RoIAlign đưa mỗi vùng về lưới đặc trưng cùng kích thước. Nhánh hộp dự đoán lớp và sửa tọa độ hộp. Nhánh mask dự đoán lưới nhị phân riêng theo lớp cho từng vùng. Khi suy luận, lấy mask của lớp được chọn, đưa về vùng hộp trong ảnh và dùng ngưỡng nếu cần mask nhị phân. Vì các vùng được dự đoán độc lập, mask của hai vật có thể chồng. Bản đồ panoptic cần quy tắc giải quyết chồng lấp và phủ các lớp stuff. [Mask R-CNN](https://arxiv.org/abs/1703.06870) · [Panoptic Segmentation](https://arxiv.org/abs/1801.00868)

### Hai cách chấm

Mask AP xếp dự đoán theo điểm trong từng lớp, ghép với nhãn cùng ảnh và lớp dựa trên IoU của **mask** tại mỗi ngưỡng, rồi lấy diện tích dưới đường precision–recall theo quy ước bộ chấm. Mỗi nhãn hợp lệ chỉ nhận một dự đoán; bản trùng thường là FP. COCO AP tổng hợp qua các ngưỡng 0,50 đến 0,95 bước 0,05 và dùng 101 mốc recall nội suy. Ví dụ một mask IoU 0,60 có thể ghép ở 0,50 nhưng không ghép ở 0,75. [COCO API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

PQ chấm từng lớp trên bản đồ panoptic. Ghép cùng lớp với IoU > 0,5. Khi mỗi phía là một phân hoạch không chồng, các cặp như vậy là duy nhất. PQ = tổng IoU của cặp ghép / (TP + 0,5FP + 0,5FN). TP là số cặp, FP là số vùng dự đoán không ghép, FN là số vùng chuẩn không ghép. Với IoU cặp đúng 0,75, TP = 1, FP = 1, FN = 1, ta có PQ = 0,75/2 = 0,375. SQ (chất lượng vùng) là IoU trung bình cặp đúng, ở đây 0,75. RQ (chất lượng nhận dạng vùng) là 1/2 = 0,5. Các điểm không có đơn vị. Khi đánh giá chính thức, dùng bộ chấm có xử lý void và crowd. [Bộ chấm Panoptic API](https://github.com/cocodataset/panopticapi)

## Thực hành Colab

### Ô 1 – Tính IoU từ tọa độ pixel

Dùng tập chỉ số pixel trên một ảnh tự tạo. Cặp thứ nhất chồng 3/4. Cặp thứ hai chồng đúng 1/2.

```python
def mask_iou(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 0.0


truth = [{0, 1, 2, 3}, {6, 7}]
pred = [{0, 1, 2}, {6}]
print([[mask_iou(a, b) for b in pred] for a in truth])
```

```text
[[0.75, 0.0], [0.0, 0.5]]
```

### Ô 2 – So mask AP50 và PQ

Chạy sau ô 1. Hai dự đoán đã xếp theo score giảm dần. Ví dụ một ảnh, một lớp, không void/crowd. Mask AP50 dùng nội suy 101 điểm. PQ dùng ngưỡng nghiêm ngặt.

```python
def scored_hits(truth, ranked, threshold):
    available = set(range(len(truth)))
    hits = []
    for mask in ranked:
        if not available:
            hits.append(False)
            continue
        def rank(index):
            return mask_iou(mask, truth[index]), -index
        best = max(available, key=rank)
        hit = mask_iou(mask, truth[best]) >= threshold
        hits.append(hit)
        if hit:
            available.remove(best)
    return hits


def ap101(hits, num_truth):
    points = [(0.0, 0.0)]
    correct = 0
    for index, hit in enumerate(hits, start=1):
        correct += hit
        points.append((correct / num_truth, correct / index))
    return sum(
        max((p for r, p in points if r >= k / 100), default=0.0)
        for k in range(101)
    ) / 101


def panoptic_quality(truth, pred):
    # Đầu vào cùng lớp và không chồng trong mỗi phía.
    matches = [mask_iou(a, b) for a in truth for b in pred
               if mask_iou(a, b) > 0.5]
    denominator = (len(truth) + len(pred)) / 2
    return sum(matches) / denominator if denominator else None


print(f"AP50 = {ap101(scored_hits(truth, pred, 0.5), len(truth)):.3f}")
print(f"PQ = {panoptic_quality(truth, pred):.3f}")
```

```text
AP50 = 1.000
PQ = 0.375
```

## Lỗi thường gặp

- Dùng IoU của hộp cho mask AP. Tính giao và hợp trên pixel của mask.
- Cho một nhãn chuẩn ghép nhiều dự đoán. Khóa nhãn sau lần ghép hợp lệ.
- Đưa mask chồng nhau vào PQ. Giải quyết chồng lấp để mỗi pixel có một mã vùng.

## Ứng dụng thực tế

- Kiểm kê hàng rời bằng mask từng kiện.
- Lập bản đồ đường, vỉa hè và xe cho ảnh đường phố.

## Tóm tắt

- Instance giữ ID vật; panoptic kết hợp thing và stuff trên cùng bản đồ.
- Mask R-CNN có nhánh mask theo vùng đã căn chỉnh.
- Mask AP dùng thứ hạng theo điểm. PQ chấm cặp vùng và mức trùng.

```text
Ảnh → đặc trưng → đề xuất vùng → RoIAlign → hộp, lớp, mask
                                                      ↓
                       mask AP ← mask có điểm    bản đồ panoptic → PQ
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Đầu ra nào tách hai kiện cùng lớp?

- A. Nhãn ảnh
- B. Semantic mask
- C. Instance mask
- D. Histogram

**Câu 2.** Sàn trong ví dụ thuộc loại gì?

- A. Thing
- B. Stuff
- C. Keypoint
- D. Proposal

**Câu 3.** RoIAlign làm gì?

- A. Lấy đặc trưng vùng theo tọa độ phân số
- B. Xóa lớp nền
- C. Chọn nhãn
- D. Xếp AP

**Câu 4.** PQ chấm đầu ra nào?

- A. Logits ảnh
- B. Hộp
- C. Tọa độ điểm
- D. Bản đồ panoptic

### Vận dụng

**Câu 5.** Mask có IoU 0,60. Có thể ghép ở ngưỡng nào?

- A. 0,75
- B. 0,95
- C. 0,50
- D. 1,00

**Câu 6.** Một cặp IoU 0,75, một FP và một FN. PQ?

- A. 0,75
- B. 0,375
- C. 0,50
- D. 1

**Câu 7.** IoU đúng 0,50 có được ghép trong PQ?

- A. Có, luôn
- B. Có khi điểm cao
- C. Có nếu là stuff
- D. Không

**Câu 8.** Hai mask dự đoán trùng nhãn duy nhất trong mask AP. Tối đa mấy TP?

- A. 1
- B. 2
- C. 3
- D. 0 luôn

### Phân tích

**Câu 9.** Mask AP50 cao nhưng AP75 thấp gợi ý kiểm tra gì?

- A. Độ chính xác biên mask
- B. FPS
- C. Tên tệp
- D. Ngẫu nhiên chia batch trước tiên

**Câu 10.** Hai mask dự đoán phủ cùng pixel. Muốn chấm PQ cần gì?

- A. Cộng hai mã vùng
- B. Tăng điểm cả hai
- C. Phân giải để pixel có một mã vùng
- D. Đổi RGB sang xám

## Bài tập thực hành

### Bài 1 – Cơ bản

Sửa dự đoán thứ hai thành {6, 7}. Tính lại PQ.

```python
edited = pred.copy()
# TODO: sửa mặt nạ thứ hai của edited rồi tính PQ
```

### Bài 2 – Trung bình

Dùng ảnh COCO val2017 và nhãn instance chính thức. Chọn ảnh có hai vật cùng lớp. So IoU hộp và IoU mask giữa hai vật. Dùng Colab và giải nén annotations vào thư mục làm việc. [COCO Downloads](https://cocodataset.org/#download)

```python
from pycocotools.coco import COCO

coco = COCO("annotations/instances_val2017.json")
# TODO: chọn hai chú thích cùng ảnh, cùng lớp và đo hai IoU
```

### Bài 3 – Thử thách

So hai quy tắc giải quyết phần chồng giữa mask thing. Tiêu chí là bản đồ hợp lệ, ghi PQ và kể một ca quy tắc xóa mất vật nhỏ.

```python
predicted_masks = [{0, 1, 2, 3}, {2, 3}]
scores = [0.9, 0.8]
# TODO: dùng hai cách ưu tiên để tạo hai bản đồ không chồng lấp
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Thing là gì? | Vật có thể đếm riêng. |
| Stuff là gì? | Vùng nền hoặc vật liệu theo lớp. |
| Mask AP dùng IoU gì? | IoU của mặt nạ. |
| PQ ghép ở ngưỡng nào? | IoU > 0,5 và cùng lớp. |
| Panoptic xử lý chồng thế nào? | Mỗi pixel có một mã hợp lệ. |

## Đọc thêm và câu hỏi chuyển bài

Có thể yêu cầu mô hình phân vùng một vật mới chỉ bằng một cú nhấp không? Tiếp tục ở [CV4.4](bai_cv4.04_phan_doan_sam.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **C**. Instance mask giữ vùng riêng từng kiện. Semantic dùng chung lớp, hai lựa chọn khác không có ID vùng.
2. **B**. Sàn là vùng nền. Thing là vật đếm được. Keypoint và proposal là kiểu đầu ra khác.
3. **A**. Nó căn chỉnh đặc trưng. Các việc còn lại nằm ngoài phép lấy mẫu.
4. **D**. PQ ghép vùng panoptic. A, B, C thiếu vùng phân hoạch.
5. **C**. 0,60 đạt 0,50. Các ngưỡng còn lại cao hơn.
6. **B**. Chia 0,75 cho 2. 0,75 là SQ, 0,5 là RQ, 1 cần khớp hoàn hảo.
7. **D**. PQ dùng > 0,5. Điểm và loại thing/stuff không đổi bất đẳng thức.
8. **A**. Một nhãn hợp lệ nhận tối đa một ghép. B, C vượt số nhãn, D bỏ cả ghép hợp lệ.
9. **A**. Hai ngưỡng phân biệt mức khớp hình học. Ba lựa chọn kia không chỉ trực tiếp vị trí lỗi.
10. **C**. Phân hoạch chỉ nhận một mã mỗi pixel. A tạo mã sai, B và D giữ chồng lấp.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Hai cặp IoU 0,75 và 1. Không còn FP/FN nên PQ là 0,875.

```python
assert panoptic_quality(truth, [pred[0], {6, 7}]) == 0.875
```

#### Bài 2 – Trung bình

Dùng pycocotools có sẵn hoặc cài riêng. Chuyển hai mask cùng ảnh thành RLE và dùng cờ crowd bằng 0.

```python
from collections import defaultdict
from pycocotools.coco import COCO
from pycocotools import mask as api

coco = COCO("annotations/instances_val2017.json")
groups = defaultdict(list)
for ann in coco.anns.values():
    if not ann["iscrowd"]:
        groups[ann["image_id"], ann["category_id"]].append(ann)
a, b = next(items[:2] for items in groups.values() if len(items) >= 2)
print("image", a["image_id"])
print("bbox", api.iou([a["bbox"]], [b["bbox"]], [0])[0, 0])
print("mask", api.iou([coco.annToRLE(a)], [coco.annToRLE(b)], [0])[0, 0])
```

#### Bài 3 – Thử thách

Có thể ưu tiên điểm hoặc ưu tiên vùng nhỏ. Duyệt thứ tự đã chọn và chỉ ghi vào pixel chưa có ID. Trước khi chấm, tô nền cho vùng còn lại và tách danh sách theo lớp.
