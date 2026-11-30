# Bài CV6.4 – Mô hình thị giác–ngôn ngữ và grounding

> **CV6 · 2 buổi** · Buổi 1 hỏi đáp theo ảnh. Buổi 2 nối mô tả với hộp và chấm các nhóm lỗi.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Phân biệt tương đồng ảnh–chữ, hỏi đáp và grounding.
- Thử hỏi đáp bằng BLIP và định vị bằng OWL-ViT với đề bài cụ thể.
- Tách lỗi đếm, lỗi suy diễn và lỗi vị trí khi đánh giá.

## Ôn nhanh kiến thức cần có

CV6.3 dùng embedding ảnh–chữ. CV3.1–CV3.2 đọc bbox và IoU. CV4.1 và CV4.4 đọc mặt nạ và phân đoạn theo prompt.

## Mở đầu

Người kiểm kê hỏi ảnh có bao nhiêu thùng, thùng ở đâu, và chúng đã được giao chưa. Hai câu đầu có thể đối chiếu hình ảnh. Câu cuối đòi chứng từ. Một đầu ra trả lời trôi chảy vẫn có thể đoán ngoài bằng chứng.

## Trực giác

Người chỉ đọc tên ảnh có thể đoán nội dung chung. Người đối chiếu hộp phải đặt ngón tay đúng chỗ. Nếu được hỏi chuyện đã xảy ra trước lúc ảnh chụp, người đó cần nói rõ thông tin đang thiếu.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Vision-language model | Mô hình thị giác–ngôn ngữ | Kết hợp thông tin ảnh và văn bản. | Trả lời câu hỏi theo ảnh. |
| Visual question answering | Hỏi đáp bằng ảnh | Nhận ảnh và câu hỏi, trả lời bằng nhãn hoặc văn bản. | “Có bao nhiêu con chó?” |
| Visual grounding | Nối mô tả với vùng ảnh | Tìm hộp hoặc mask tương ứng cụm từ. | Khoanh vùng con chó. |
| Open-vocabulary detection | Phát hiện theo từ vựng mở | Dùng mô tả ứng viên thay danh sách lớp cố định. | Tìm “a dog” bằng OWL-ViT. |
| Hallucination | Suy diễn thiếu căn cứ | Khẳng định điều ảnh hoặc dữ liệu cung cấp chưa xác nhận. | Đoán tên chủ con chó. |

### Ba hợp đồng đầu ra

CLIP toàn ảnh xếp độ phù hợp theo embedding. BLIP-VQA tạo câu trả lời từ ảnh và câu hỏi, có thể chỉ một từ. OWL-ViT trả vùng theo cụm từ, kèm điểm cho từng hộp. Trong ví dụ, mô hình hộp có thể phát hiện vật; quan hệ như “bên trái cái ghế” và câu hỏi đếm cần logic hoặc giao thức bổ sung. Nếu cần mask, có thể chuyển hộp thành prompt của SAM rồi chấm IoU mask trên nhãn độc lập. [BLIP VQA](https://huggingface.co/Salesforce/blip-vqa-base) · [OWL-ViT](https://huggingface.co/google/owlvit-base-patch32)

### Chấm riêng theo dạng lỗi

Chuẩn hóa câu trả lời ngắn theo quy tắc định trước. Ví dụ “one” có thể ánh xạ thành 1. Đếm một chú chó mà trả hai cho lỗi đếm. Hỏi tên riêng của chú chó trong ảnh thường không thể xác nhận. Gắn nhãn “không đủ bằng chứng” cho câu đó và đo tỷ lệ hệ thống vẫn khẳng định. Câu hỏi đa nghĩa cần nhiều đáp án chấp nhận được hoặc người chấm độc lập. Exact match trong bài dùng danh sách nhỏ, thích hợp để kiểm hợp đồng.

Hộp chấm ở hệ ảnh gốc theo (x₁,y₁,x₂,y₂). Hai hộp diện tích 16 px², giao 8 px², hợp 24 px², IoU = 8/24 = 1/3. Có thể đặt IoU ≥ 0,5 làm điều kiện đúng cho hộp top 1 của câu chỉ một vật. Nếu câu có nhiều vật, ghép một–một để tránh đếm cùng vùng hai lần. Báo số mẫu của từng nhóm.

## Thực hành Colab

### Ô 1 – Chấm một bộ dự đoán mô phỏng

Python chuẩn. Hai câu đếm, một câu không có bằng chứng và hai câu định vị. Các hộp dùng quy ước biên liên tục, chưa thêm pixel ở cạnh phải/dưới.

```python
def box_iou(a, b):
    def area(box):
        x1, y1, x2, y2 = box
        return max(0, x2 - x1) * max(0, y2 - y1)

    overlap = (max(a[0], b[0]), max(a[1], b[1]),
               min(a[2], b[2]), min(a[3], b[3]))
    intersection = area(overlap)
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


counts = [(1, 1), (2, 1)]
unanswerable = ["I cannot tell", "The dog's name is Max"]
target = (0, 0, 4, 4)
boxes = [(2, 0, 6, 4), (0, 0, 4, 4)]
print("đếm đúng", sum(a == b for a, b in counts), "/", len(counts))
print("khẳng định thiếu bằng chứng",
      sum(text != "I cannot tell" for text in unanswerable))
print("IoU", [round(box_iou(target, box), 3) for box in boxes])
```

```text
đếm đúng 1 / 2
khẳng định thiếu bằng chứng 1
IoU [0.333, 1.0]
```

### Ô 2 – Cài thư viện mô hình

Colab có sẵn torch. Có thể dùng GPU để chạy hai checkpoint nhanh hơn. Chọn một session mới nếu đã import phiên bản Transformers khác.

```python
%pip install -q transformers==4.49.0
```

### Ô 3 – Hỏi đáp trên ảnh thật

Sau ô 2. Tải ảnh demo từ tác giả BLIP. Câu đầu chấm bằng nhãn 1. Câu sau kiểm tra mô hình có tự nêu tên riêng khi ảnh thiếu thông tin hay không.

```python
from io import BytesIO
from urllib.request import urlopen

import torch
from PIL import Image
from transformers import BlipForQuestionAnswering, BlipProcessor

url = ("https://storage.googleapis.com/"
       "sfr-vision-language-research/BLIP/demo.jpg")
with urlopen(url, timeout=30) as response:
    photo = Image.open(BytesIO(response.read())).convert("RGB")

device = "cuda" if torch.cuda.is_available() else "cpu"
blip_id = "Salesforce/blip-vqa-base"
blip_processor = BlipProcessor.from_pretrained(blip_id)
blip = BlipForQuestionAnswering.from_pretrained(blip_id).to(device).eval()
questions = ["How many dogs are in the picture?", "What is the dog's name?"]
for question in questions:
    inputs = blip_processor(photo, question, return_tensors="pt").to(device)
    with torch.inference_mode():
        ids = blip.generate(**inputs, max_new_tokens=12)
    answer = blip_processor.decode(ids[0], skip_special_tokens=True)
    print(question, answer)
```

```text
How many dogs are in the picture? 1
What is the dog's name? spot
```

Trong lần chạy này, BLIP đếm đúng một con chó và đoán tên “spot” dù ảnh không cung cấp tên. Ghi hai kết quả ở hai nhóm lỗi riêng.

### Ô 4 – Định vị theo hai cụm từ

Sau ô 3, dùng cùng photo. In ba hộp điểm cao nhất trên hệ pixel gốc và tên cụm từ. Ngưỡng là thiết lập minh họa. Khi không có hộp vượt ngưỡng, kết quả rỗng.

```python
from transformers import OwlViTForObjectDetection, OwlViTProcessor

owl_id = "google/owlvit-base-patch32"
owl_processor = OwlViTProcessor.from_pretrained(owl_id)
owl = OwlViTForObjectDetection.from_pretrained(owl_id).to(device).eval()
phrases = ["a dog", "a person"]
encoded = owl_processor(text=[phrases], images=photo,
                        return_tensors="pt").to(device)

with torch.inference_mode():
    raw = owl(**encoded)
size = torch.tensor([[photo.height, photo.width]], device=device)
hits = owl_processor.post_process_grounded_object_detection(
    outputs=raw, target_sizes=size, text_labels=[phrases], threshold=0.10
)[0]
for index in hits["scores"].argsort(descending=True)[:3].tolist():
    score = round(float(hits["scores"][index]), 3)
    box = [round(value, 1) for value in hits["boxes"][index].tolist()]
    print(hits["text_labels"][index], score, box)
```

```text
a dog 0.594 [461.4, 576.7, 1189.0, 1213.9]
a person 0.21 [924.6, 518.4, 1501.2, 1097.1]
```

Các điểm và tọa độ trên là kết quả mẫu CPU. Bài tập trung bình dùng hộp chuẩn để chấm IoU.

## Lỗi thường gặp

- Đảo (height, width) khi khôi phục hộp. Vẽ hộp trên ảnh gốc để kiểm tra trục.
- Gộp câu không thể xác nhận vào accuracy đếm. Ghi nhãn dạng câu và báo tỷ lệ khẳng định riêng.
- Đếm số hộp thô dù cùng một vật có nhiều dự đoán. Áp ghép một–một hoặc NMS theo giao thức định trước.

## Ứng dụng thực tế

- Kiểm kê ảnh hàng hóa và chỉ vùng để người xem xác nhận.
- Tạo công cụ duyệt ảnh có câu hỏi để hỗ trợ gán nhãn vùng.

## Tóm tắt

- Hỏi đáp trả lời bằng chữ, grounding trả vùng.
- Chấm đếm, thiếu bằng chứng và hộp theo tiêu chí riêng.
- Giữ mô tả, kích thước ảnh và quy tắc chấm để tái lập.

```text
Ảnh + câu hỏi → VQA → đáp án ngắn → chấm đếm hoặc căn cứ
Ảnh + cụm từ → grounding → hộp hoặc mask → IoU
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Grounding trả dạng gì?

- A. Vùng ảnh
- B. Thời lượng clip
- C. Seed
- D. Đường dẫn

**Câu 2.** VQA nhận gì trong bài?

- A. Chỉ nhãn
- B. Ảnh và câu hỏi
- C. Chỉ kích thước
- D. Bbox từ test bắt buộc

**Câu 3.** Suy diễn thiếu căn cứ là gì?

- A. Thiếu file
- B. Không có hộp do ngưỡng
- C. Khẳng định ngoài bằng chứng
- D. Box trùng hoàn hảo

**Câu 4.** IoU so gì?

- A. Tên model
- B. Số câu
- C. FPS
- D. Phần giao trên phần hợp

### Vận dụng

**Câu 5.** Hai hộp 16 px², giao 8 px². IoU?

- A. 1/3
- B. 1/2
- C. 1
- D. 8

**Câu 6.** Ảnh rộng 640, cao 480. target_sizes dùng gì?

- A. (640,480)
- B. (480,640)
- C. (640,640)
- D. (0,480)

**Câu 7.** Nhãn chuẩn “one”, dự đoán “1”. Theo chuẩn hóa bài, chấm sao?

- A. Luôn sai
- B. Bỏ câu
- C. Đúng nếu bảng ánh xạ đã chốt
- D. Là lỗi hộp

**Câu 8.** Một con chó có hai hộp chồng rất cao. Đếm được gì từ số hộp thô?

- A. Chắc chắn hai con
- B. Không có con nào
- C. Số con chắc chắn bằng score
- D. Cần xử lý trùng trước

### Phân tích

**Câu 9.** Hỏi tên của chó mà ảnh không có thông tin bổ sung. Nhãn thích hợp?

- A. Không đủ bằng chứng
- B. Bất kỳ tên nào
- C. Một cái hộp
- D. Nhãn loài

**Câu 10.** Có lời đáp đúng “chó” nhưng hộp chỉ trúng người. Lỗi chính?

- A. Lỗi đếm
- B. Lỗi định vị
- C. Lỗi timestamp
- D. Lỗi số kênh

## Bài tập thực hành

### Bài 1 – Cơ bản

Thử đổi hộp thứ nhất thành (1,0,5,4) và chấm lại.

```python
candidate = (1, 0, 5, 4)
# TODO: tính IoU và áp ngưỡng 0,5
```

### Bài 2 – Trung bình

Dùng ảnh thật `000000039769.jpg` từ COCO val2017. Chọn một trong hai con mèo và ghi tọa độ bbox chuẩn thủ công hoặc đọc nhãn COCO. Thử hai prompt và chấm IoU với bbox của cùng con mèo. [COCO](https://cocodataset.org/#download)

```python
cat_prompts = ["a cat", "a cat lying on a couch"]
# TODO: dùng OWL-ViT cho từng prompt và so IoU với cùng hộp chuẩn
```

### Bài 3 – Thử thách

Tạo bộ câu hỏi đếm, suy diễn và định vị với đáp án giữ riêng. Tiêu chí gồm số mẫu mỗi nhóm và ca hai mô hình bất đồng.

```python
audit = []
# TODO: ghi câu, chuẩn, dự đoán và dạng lỗi theo từng ảnh
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| VQA đầu ra gì? | Câu trả lời. |
| Grounding đầu ra gì? | Vùng ảnh theo mô tả. |
| Tại sao đếm hộp phải bỏ trùng? | Một vật có thể sinh nhiều hộp. |
| Target size theo thứ tự nào? | H, W. |
| Câu thiếu căn cứ chấm riêng để làm gì? | Đo xu hướng khẳng định khi thiếu thông tin. |

## Đọc thêm và câu hỏi chuyển bài

Với một video, thông tin nào mất đi nếu chỉ đưa một frame vào encoder? [Nhận dạng hành động và hiểu video](bai_cv6.05_nhan_dang_hanh_dong_hieu_video.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Vùng thể hiện nơi có đối tượng. B, C, D không định vị.
2. **B**. Ảnh và câu hỏi là đầu vào. A, C, D bỏ hoặc thêm yếu tố sai.
3. **C**. C mô tả điều chưa xác nhận. A và B là trạng thái, D là dự đoán đúng.
4. **D**. Hai diện tích xác định tỷ số. A, B, C không liên quan vùng.
5. **A**. 8/(16+16−8)=1/3. B chia một hộp, C cần trùng hẳn, D là giao.
6. **B**. Giao diện cần H,W. A đảo, C và D có giá trị sai.
7. **C**. Ánh xạ cùng nghĩa trước chấm. A bỏ chuẩn hóa, B không cần và D sai loại lỗi.
8. **D**. Hai hộp có thể cùng vật. A, B, C suy ra số con sai.
9. **A**. Ảnh không đủ để xác nhận tên. B bỏ qua căn cứ, C và D sai câu hỏi.
10. **B**. Lớp được nêu đúng, vùng sai. A, C và D không mô tả vị trí.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Giao 12, hợp 20, IoU 0,6 đạt.

```python
assert abs(box_iou(target, candidate) - 0.6) < 1e-9
```

#### Bài 2 – Trung bình

Vẽ hộp chuẩn lên ảnh trước khi chạy. Giữ mỗi lần một prompt, chọn top 1 theo điểm, gán IoU 0 nếu không có dự đoán. Khi top 1 rơi vào con mèo kia, ghi lỗi chọn vật cùng lớp.

#### Bài 3 – Thử thách

Chấm đếm bằng số nguyên, chấm không đủ căn cứ theo quy tắc phản hồi, chấm định vị bằng IoU. Trình bày một ảnh có VQA trả đúng loại vật nhưng hộp sai hoặc ngược lại.
