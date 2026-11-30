# Bài CV4.4 – Phân đoạn theo lời nhắc với SAM

> **CV4 · 2 buổi** · Buổi 1 thử điểm và hộp. Buổi 2 đo độ nhạy với prompt và miền ảnh.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Tạo mask từ điểm hoặc hộp với SAM.
- Chọn mask bằng điểm chất lượng dự đoán.
- Đo độ nhạy khi lệch prompt và phân tích lỗi khi đổi miền.

## Ôn nhanh kiến thức cần có

Ôn tọa độ ảnh ở CV1.5, nhãn và IoU mask ở CV4.2, đầu ra instance ở CV4.3.

## Mở đầu

Một nhóm cần khoanh mẫu vật trên ảnh mới. Người gán nhãn có thể chỉ vào vật nhanh hơn vẽ từng cạnh. Họ cần biết khi nào một cú nhấp đủ rõ và khi nào phải vẽ hộp hoặc thêm điểm nền.

## Trực giác

Khi nghe “lấy vật ở đây”, người đối diện có thể chọn cả chiếc xe, một bánh xe hoặc vùng xe cùng bóng. Chỉ thêm “đừng lấy vùng này” hoặc khoanh khung quanh xe giúp thu hẹp lựa chọn.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Promptable segmentation | Phân đoạn theo lời nhắc | Dùng tín hiệu vị trí để chọn vùng cần tách. | Điểm nằm giữa thân xe. |
| Image embedding | Biểu diễn ảnh | Đặc trưng ảnh có thể dùng lại với nhiều prompt. | Dùng một ảnh cho 10 lần nhấp. |
| Positive / negative point | Điểm vật / điểm nền | Điểm gợi ý đưa vào hoặc loại khỏi vùng. | Một điểm trên xe và một điểm trên bóng. |
| Predicted IoU | IoU dự đoán | Điểm mô hình tự ước lượng cho mask ứng viên. | Hai mask có điểm 0,82 và 0,65. |
| Domain shift | Thay đổi miền dữ liệu | Điều kiện ảnh sử dụng khác với điều kiện đối chứng hoặc dữ liệu học. | Ảnh thường chuyển sang ảnh hồng ngoại. |

### Ba bước suy luận

Bộ mã hóa ảnh chạy một lần. Bộ mã hóa prompt biến điểm và hộp thành đặc trưng. Bộ giải mã kết hợp hai phần để trả mask và điểm chất lượng. Với SAM bản đầu, điểm ở dạng (x, y), x là cột và y là hàng, đo theo pixel trong ảnh gốc. Hộp có dạng (x trái, y trên, x phải, y dưới). Điểm có nhãn 1 gợi ý vật và 0 gợi ý nền. Khi có nhiều mask, chọn bằng điểm dự đoán nếu không có nhãn tại thời điểm sử dụng. Dùng IoU thật để đánh giá sau đó. SAM trả vùng, hệ thống vẫn cần bước gán lớp nếu muốn biết vùng là loại vật gì. [Bài báo SAM](https://openaccess.thecvf.com/content/ICCV2023/papers/Kirillov_Segment_Anything_ICCV_2023_paper.pdf) · [SamPredictor](https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/predictor.py)

### Thiết kế phép thử theo cặp

Giữ checkpoint và ảnh cố định rồi dịch điểm sang trái hoặc phải theo một khoảng đã công bố. Chấm từng cách bằng cùng mặt nạ chuẩn. Với điểm giữa có IoU 0,80 và điểm dịch có IoU 0,55, mức giảm là 0,25 điểm IoU. Nếu so ảnh A với ảnh B, thay đổi có thể đến từ miền ảnh, vật thể hoặc cách nhấp. Đối chứng đơn giản là cùng ảnh và cùng prompt ở hai bản RGB và thang xám. Đó là mô phỏng có kiểm soát. Để kết luận trên miền thật, lặp lại với ảnh và nhãn độc lập của miền đích. Prompt lấy từ nhãn giúp kiểm soát vị trí trong bài thực hành. Khi đo hệ thống vận hành, lấy prompt từ người hoặc detector thật.

## Thực hành Colab

### Ô 1 – Cài SAM

Chọn runtime GPU nếu có. Ô cài đặt chạy riêng.

```python
%pip install -q git+https://github.com/facebookresearch/segment-anything.git
```

### Ô 2 – Nạp checkpoint

Chạy sau ô 1. Tải trọng số ViT-B do Meta phát hành, khoảng 375 MB. CPU chạy được nhưng chậm hơn.

```python
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry

weights = Path("sam_vit_b_01ec64.pth")
if not weights.is_file():
    base = "https://dl.fbaipublicfiles.com/segment_anything/"
    temp = weights.with_suffix(".part")
    urlretrieve(base + weights.name, temp)
    temp.replace(weights)

device = "cuda" if torch.cuda.is_available() else "cpu"
sam = sam_model_registry["vit_b"](checkpoint=str(weights)).to(device).eval()
predictor = SamPredictor(sam)
print(device)
```

```text
cuda
```

### Ô 3 – Chuẩn bị ảnh và ba prompt

Chạy sau ô 2. Dùng ảnh 128 × 128 do bài tạo, với hai hình chữ nhật giống màu. Chỉ hình bên trái là vật cần chọn.

```python
image = np.full((128, 128, 3), 235, dtype=np.uint8)
image[32:96, 20:58] = [70, 140, 190]
image[32:96, 69:107] = [70, 140, 190]
truth = np.zeros((128, 128), dtype=bool)
truth[32:96, 20:58] = True

prompts = {
    "điểm giữa": dict(point_coords=np.array([[39, 64]]),
                     point_labels=np.array([1])),
    "điểm lệch": dict(point_coords=np.array([[62, 64]]),
                     point_labels=np.array([1])),
    "hộp": dict(box=np.array([19, 31, 58, 96])),
}
print(image.shape, truth.sum())
```

```text
(128, 128, 3) 2432
```

### Ô 4 – So prompt và điều kiện ảnh

Chạy sau ô 3. Mỗi điều kiện mã hóa ảnh một lần. In ba dòng mỗi điều kiện. Điểm và IoU thực tế phụ thuộc checkpoint, runtime và ảnh. Dùng dòng kết quả để đối chiếu các cột.

```python
def prompt_report(image, truth, prompts, condition):
    predictor.set_image(image)
    for name, prompt in prompts.items():
        masks, scores, _ = predictor.predict(
            multimask_output="box" not in prompt, **prompt
        )
        best = int(scores.argmax())
        mask = masks[best]
        union = np.count_nonzero(mask | truth)
        iou = np.count_nonzero(mask & truth) / union if union else 1.0
        print(condition, name, mask.shape, round(float(scores[best]), 3),
              round(iou, 3))


print("điều kiện | prompt | shape | điểm dự đoán | IoU thật")
prompt_report(image, truth, prompts, "RGB")
gray = np.array(Image.fromarray(image).convert("L").convert("RGB"))
prompt_report(gray, truth, prompts, "xám")
```

```text
điều kiện | prompt | shape | điểm dự đoán | IoU thật
RGB điểm giữa (128, 128) <điểm dự đoán> <IoU thật>
```

## Lỗi thường gặp

- Đảo cột và hàng khiến điểm nằm sai vật. Vẽ điểm trên ảnh theo x, y trước khi chạy.
- So điểm tự tin với IoU thật như cùng một số đo. In cả hai cột và dùng nhãn để chấm IoU.
- Đổi luôn checkpoint, ảnh và prompt rồi quy toàn bộ sai số cho miền. So theo cặp và giữ các yếu tố còn lại cố định.

## Ứng dụng thực tế

- Gợi ý vùng cho người gán nhãn ảnh sản phẩm.
- Khoanh đối tượng tương tác khi chỉnh sửa ảnh.

## Tóm tắt

- Mã hóa ảnh một lần cho nhiều prompt.
- Chọn mask bằng điểm mô hình, chấm bằng nhãn thật.
- Kiểm tra dịch prompt và đổi miền với phép thử theo cặp.

```text
Ảnh → biểu diễn ảnh ─┐
Điểm hoặc hộp ───────┴→ decoder → mask ứng viên → chọn → chấm
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Điểm SAM có thứ tự nào?

- A. y, x
- B. x, y
- C. lớp, x
- D. x, lớp

**Câu 2.** Nhãn điểm 0 nghĩa là gì?

- A. Vật
- B. ID lớp 0 cần phân đoạn
- C. Nền cần loại
- D. Ảnh số 0

**Câu 3.** Có thể giữ lại gì cho nhiều prompt cùng ảnh?

- A. Embedding ảnh
- B. Mask chuẩn bắt buộc
- C. Tọa độ hộp cũ bắt buộc
- D. Điểm dự đoán cũ bắt buộc

**Câu 4.** Muốn biết IoU thật cần gì?

- A. Chỉ điểm SAM
- B. Tên ảnh
- C. Kích thước tensor
- D. Mask chuẩn

### Vận dụng

**Câu 5.** Hai mask có điểm dự đoán 0,8 và 0,6. Không có nhãn. Chọn thế nào theo bài?

- A. Mask thứ hai
- B. Mask thứ nhất
- C. Lấy trung bình điểm làm mask
- D. Xóa cả hai

**Câu 6.** IoU giảm từ 0,80 xuống 0,55. Giảm bao nhiêu điểm IoU?

- A. 0,15
- B. 0,45
- C. 0,25
- D. 1,35

**Câu 7.** Muốn thử thêm điểm nền tại (62, 64), thêm nhãn nào?

- A. 0
- B. 1
- C. 2
- D. 255

**Câu 8.** Hộp quanh góc trái trên (10, 20), phải dưới (30, 50) truyền thế nào?

- A. [20,10,50,30]
- B. [10,20,20,30]
- C. [30,50,10,20]
- D. [10,20,30,50]

### Phân tích

**Câu 9.** Prompt lấy từ mask chuẩn giúp đo gì?

- A. Chất lượng hệ thống người dùng đầy đủ
- B. Chất lượng có điều kiện khi vị trí prompt được kiểm soát
- C. Tốc độ detector
- D. Độ đúng nhãn lớp

**Câu 10.** Cùng ảnh RGB và xám cho IoU khác. Kết luận nào phù hợp?

- A. Mọi ảnh miền đích sẽ giảm như vậy
- B. Luôn phải bỏ ảnh xám
- C. Mức nhạy của ca đối chứng này
- D. Sai số do đổi checkpoint

## Bài tập thực hành

### Bài 1 – Cơ bản

Thêm điểm dương ở giữa và điểm âm ở hình bên phải. Chạy lại báo cáo.

```python
coords = np.array([[39, 64], [88, 64]])
# TODO: đặt nhãn cho hai điểm rồi chạy prompt_report
```

### Bài 2 – Trung bình

Dùng Oxford-IIIT Pet từ CV4.1. So điểm dương trong vật với hộp mặt nạ. Báo IoU có bỏ biên trimap. [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)

```python
photo, trimap = pets[0]
labels = np.asarray(trimap)
# TODO: lấy prompt từ ID vật, bỏ vùng biên khi tính IoU
```

### Bài 3 – Thử thách

So prompt do người nhấp với prompt do hộp detector tạo. Tiêu chí gồm cùng ảnh kiểm tra, ghi số prompt, điểm IoU và ít nhất hai lỗi có ảnh chồng.

```python
def compare_prompt_sources(photo, truth, human_click, detector_box):
    # TODO: chạy hai prompt trên cùng ảnh và trả hai IoU
    raise NotImplementedError
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Điểm dương có ID gì? | 1. |
| Hộp theo định dạng nào? | xyxy. |
| Tái sử dụng phần nào? | Đặc trưng ảnh. |
| Chọn mask ở runtime bằng gì? | Điểm dự đoán hoặc quy tắc vận hành đã định. |
| Chấm đổi miền thế nào? | Giữ cấu hình, so với nhãn trên hai điều kiện. |

## Đọc thêm và câu hỏi chuyển bài

Nếu chỉ cần khớp cổ tay hoặc góc linh kiện, đầu ra gọn hơn mặt nạ là gì? Tiếp tục ở [CV4.5](bai_cv4.05_diem_moc_uoc_luong_tu_the.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **B**. API nhận cột rồi hàng. A đảo trục. C và D đưa lớp vào tọa độ.
2. **C**. Điểm 0 là gợi ý nền. Các nghĩa khác không đúng giao diện.
3. **A**. Embedding ảnh được dùng lại. Nhãn, hộp và điểm cũ không bắt buộc.
4. **D**. IoU thật so với nhãn. Ba thông tin kia không xác định phần giao.
5. **B**. Lấy mask có điểm cao hơn. Ba cách kia không theo quy tắc đã định.
6. **C**. Lấy 0,80 trừ 0,55. A và B sai hiệu, D là tổng.
7. **A**. 0 biểu thị nền. 1 là vật, 2 và 255 không phải hai nhãn điểm dùng ở đây.
8. **D**. API dùng xyxy. A đảo trục, B dùng chiều rộng và cao, C đảo hai góc.
9. **B**. Vị trí được cung cấp từ chuẩn. A cần prompt thực, C và D ngoài đầu ra đo.
10. **C**. Chỉ có một thay đổi ảnh được thử trên ca này. A và B vượt bằng chứng, D trái điều kiện.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Tọa độ thứ hai có nhãn 0. Chấm bằng cùng mask chuẩn.

```python
two_points = dict(point_coords=np.array([[39, 64], [88, 64]]),
                  point_labels=np.array([1, 0]))
prompt_report(image, truth, {"hai điểm": two_points}, "RGB")
```

#### Bài 2 – Trung bình

Chọn một điểm chắc chắn nằm trong vật và hộp bao vùng vật. Khi chấm, bỏ pixel ID 3.

```python
photo, trimap = pets[0]
labels = np.asarray(trimap)
target = labels == 1
rows, cols = np.nonzero(target)
index = len(rows) // 2
point = np.array([[cols[index], rows[index]]])
box = np.array([cols.min(), rows.min(), cols.max(), rows.max()])
predictor.set_image(np.asarray(photo.convert("RGB")))
for prompt in (dict(point_coords=point, point_labels=np.array([1])),
               dict(box=box)):
    masks, scores, _ = predictor.predict(**prompt)
    pred = masks[scores.argmax()]
    valid = labels != 3
    print(np.count_nonzero(pred & target & valid)
          / np.count_nonzero((pred | target) & valid))
```

#### Bài 3 – Thử thách

Ghi nguồn prompt theo ảnh. Chọn mask bằng điểm dự đoán trong cả hai nhánh. Báo IoU trung bình và chênh lệch mỗi ảnh. Đọc riêng lỗi chọn cả vật cạnh bên và lỗi mất vùng nhỏ.
