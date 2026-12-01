# Bài NLP3.4 – Nhận diện thực thể và gán nhãn chuỗi

Bài học kéo dài **2 buổi**. Buổi 1 luyện BIO và căn nhãn. Buổi 2 chạy một bộ gán nhãn token và chấm ở mức thực thể.

## 🎯 Mục tiêu bài học

Sau bài này bạn có thể…

- Gán BIO trên đơn vị từ đã xác định.
- Căn nhãn từ với token con và chiếu kết quả về từ.
- Giải mã loại và biên thực thể từ dãy dự đoán.
- Tính precision, recall và F1 theo thực thể khớp cả biên lẫn loại.

## 🔗 Ôn nhanh kiến thức cần có

- [NLP2.4](../giai_doan_nlp2/bai_nlp2.04_token_con_bpe_wordpiece_unigram.md) trình bày token con.
- [NLP3.2](bai_nlp3.02_fine_tuning_phan_loai_van_ban.md) dùng cross-entropy và PyTorch.
- [NLP3.3](bai_nlp3.03_mo_hinh_tieng_viet_va_da_ngon_ngu.md) phân biệt tách từ và mã hóa token.

## 🧩 Đố vui với hai nét bút

Trong “Minh học ở Hà Nội”, hãy gạch chân tên người và đóng khung địa danh. Nếu chỉ đóng khung “Hà”, bạn đã tìm đúng loại nhưng có giao đúng địa chỉ cho hệ thống bản đồ không?

## 💡 Trực giác

Hãy tưởng tượng mỗi từ được dán nhãn đầu cụm, nhãn đi tiếp hoặc nhãn ngoài cụm. Khi máy chẻ một từ thành nhiều mảnh, ta dán nhãn huấn luyện lên mảnh đầu. Khi ghép kết quả, ta quay về đúng các hàng từ người gán nhãn nhìn thấy.

## 📖 Một nhãn mỗi đơn vị

### 📌 Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ví dụ |
|---|---|---|
| Named entity recognition (NER) | Nhận diện thực thể có tên | Tìm địa danh “Hà Nội”. |
| Sequence labeling | Gán nhãn chuỗi | Mỗi đơn vị trong câu nhận một nhãn. |
| BIO tagging | Nhãn đầu, tiếp tục, ngoài | “Hà Nội” nhận B-LOC, I-LOC khi tách hai đơn vị. |
| First-subword alignment | Căn vào token con đầu | Một từ tách ba mảnh thì chỉ mảnh đầu nhận nhãn thật. |
| Entity span | Khoảng thực thể | `(3, 5, "LOC")` là địa danh từ vị trí 3 đến trước 5. |

| Đơn vị | Minh | học | ở | Hà | Nội |
|---|---|---|---|---|---|
| BIO | B-PER | O | O | B-LOC | I-LOC |

Nếu `Hà` tách hai token con, token đầu nhận B-LOC, token tiếp theo nhận `-100`. Các vị trí đặc biệt và đệm cũng nhận `-100` để loss bỏ qua. `attention_mask` vẫn có thể bằng 1 cho token con thứ hai. Mặt nạ chú ý và mặt nạ loss có vai trò khác nhau. Đầu gán nhãn token trả shape `(B, L, C)` với `B` là số câu, `L` là số token sau đệm và `C` là số nhãn BIO. Dùng `argmax` trên chiều nhãn. [Tài liệu Hugging Face về token classification](https://huggingface.co/docs/transformers/tasks/token_classification)

Chấm một thực thể là đúng khi khớp loại và hai biên. Nếu máy trả “Minh” và “Hà” trong khi nhãn thật là “Minh” và “Hà Nội”, thì TP=1, FP=1, FN=1. Precision `TP/(TP+FP)` và recall `TP/(TP+FN)` đều bằng 0,5. F1 `2TP/(2TP+FP+FN)` cũng bằng 0,5. Các tỷ lệ không có đơn vị. Đếm theo từng câu rồi cộng gộp, vì hai thực thể có cùng vị trí ở hai câu riêng vẫn là hai thực thể.

## 💻 Thực hành trên Colab

Dùng vài câu tự tạo để kiểm tra căn nhãn và một đầu gán nhãn luyện trên dữ liệu mô phỏng. Chỉ dùng ví dụ này để kiểm tra quy trình. Bài 2 có dữ liệu thật và điều kiện sử dụng riêng.

### Ô 0 – Cài thư viện

Chạy một lần trong phiên mới. PyTorch dùng bản có sẵn trên Colab.

```python
%pip install -q "transformers==4.57.6"
```

### Ô 1 – Giải mã BIO và chấm bằng tay

Sau Ô 0, chạy các hàm thuần Python. Quy ước của bài xử lý I sai ngữ cảnh như một điểm bắt đầu và nên ghi số lần quy tắc được kích hoạt trong bài làm.

```python
def spans(tags):
    entities, start, active = set(), None, None
    for i, tag in enumerate([*tags, "O"]):
        prefix, _, kind = tag.partition("-")
        continues = prefix == "I" and kind == active
        if continues:
            continue
        if active is not None:
            entities.add((start, i, active))
        start, active = (None, None) if prefix == "O" else (i, kind)
    return entities

def entity_scores(gold, pred):
    tp, fp, fn = 0, 0, 0
    for a, b in zip(gold, pred, strict=True):
        expected, actual = spans(a), spans(b)
        tp += len(expected & actual)
        fp += len(actual - expected)
        fn += len(expected - actual)
    return {
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }

gold = ["B-PER", "O", "O", "B-LOC", "I-LOC"]
pred = ["B-PER", "O", "O", "B-LOC", "O"]
print(sorted(spans(gold)))
print(entity_scores([gold], [pred]))
```

```text
[(0, 1, 'PER'), (3, 5, 'LOC')]
{'precision': 0.5, 'recall': 0.5, 'f1': 0.5}
```

### Ô 2 – Căn nhãn với token con

Sau Ô 1, nạp tokenizer nhanh. Truyền danh sách đơn vị đã tách với `is_split_into_words=True`. Mã tự tạo lô nhỏ và giữ toàn bộ từ, nên ví dụ chưa cắt. Với văn bản dài cần chọn giới hạn và thống kê từ hay thực thể bị mất.

```python
from transformers import AutoTokenizer

MODEL_ID = "distilbert/distilbert-base-multilingual-cased"
MODEL_REV = "45c032ab32cc946ad88a166f7cb282f58c753c2e"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
tags = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"]
label_id = {name: i for i, name in enumerate(tags)}

def first_positions(word_ids):
    previous = None
    for position, word_id in enumerate(word_ids):
        if word_id is not None and word_id != previous:
            yield position, word_id
        previous = word_id

def align(batch_words, batch_tags):
    batch = tokenizer(
        batch_words, is_split_into_words=True, padding=True, return_tensors="pt"
    )
    labels = []
    for i, row_tags in enumerate(batch_tags):
        row = [-100] * batch["input_ids"].shape[1]
        for position, word_id in first_positions(batch.word_ids(i)):
            row[position] = label_id[row_tags[word_id]]
        labels.append(row)
    return batch, labels

words = ["Minh", "học", "ở", "Hà", "Nội"]
encoded, aligned = align([words], [gold])
print("Số từ đã nhận nhãn:", sum(value != -100 for value in aligned[0]))
print(list(zip(encoded.tokens(0), encoded.word_ids(0), aligned[0])))

# Giữ Hà_Nội là một đơn vị nhãn để quan sát các token con cùng chỉ số.
joined, joined_labels = align([["Hà_Nội"]], [["B-LOC"]])
print(list(zip(joined.tokens(0), joined.word_ids(0), joined_labels[0])))
```

```text
Số từ đã nhận nhãn: 5
```

Các dòng sau có token, chỉ số từ và nhãn. Ở ví dụ `Hà_Nội`, chọn tất cả vị trí có cùng chỉ số từ 0. Chỉ vị trí đầu nhận B-LOC, các token con đi sau và token đặc biệt nhận `-100`.

### Ô 3 – Cập nhật đầu gán nhãn

Sau Ô 2, nạp DistilBERT, đóng băng encoder và huấn luyện đầu mới trên ba câu tự tạo. Seed 42 cho khởi tạo. Đọc loss và shape. Điểm số trên ví dụ nhỏ phụ thuộc kernel và thiết bị.

```python
import torch
from transformers import AutoModelForTokenClassification, set_seed

set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_ID, revision=MODEL_REV, num_labels=len(tags),
    id2label=dict(enumerate(tags)), label2id=label_id,
).to(device)
model.base_model.requires_grad_(False)
optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad), lr=0.003
)

train_words = [
    ["Lan", "đến", "Hà", "Nội"],
    ["Minh", "học", "ở", "Huế"],
    ["An", "sống", "ở", "Đà", "Nẵng"],
]
train_tags = [
    ["B-PER", "O", "B-LOC", "I-LOC"],
    ["B-PER", "O", "O", "B-LOC"],
    ["B-PER", "O", "O", "B-LOC", "I-LOC"],
]
batch, labels = align(train_words, train_tags)
labels = torch.tensor(labels, device=device)
model.train()
for step in range(12):
    optimizer.zero_grad()
    output = model(**batch.to(device), labels=labels)
    output.loss.backward()
    optimizer.step()
print("Shape logits:", tuple(output.logits.shape))
print("Loss cuối:", round(output.loss.item(), 3))
```

Kết quả mẫu trên CPU. Shape có ba hàng, chín vị trí sau đệm và năm nhãn. Cảnh báo đầu phân loại khởi tạo mới là dự kiến.

```text
Shape logits: (3, 9, 5)
Loss cuối: 0.266
```

### Ô 4 – Đưa dự đoán về từ và chấm

Sau Ô 3, dùng câu minh họa ở Ô 2 làm ví dụ giữ riêng. Tái dùng vị trí token đầu mỗi từ và đối chiếu span.

```python
model.eval()
with torch.inference_mode():
    ids = model(**encoded.to(device)).logits.argmax(-1)[0].tolist()
prediction = [tags[ids[i]] for i, _ in first_positions(encoded.word_ids(0))]
print(list(zip(words, gold, prediction, strict=True)))
print(entity_scores([gold], [prediction]))
```

Dự kiến có năm hàng từ trong danh sách đầu ra và ba tỷ lệ từ 0 đến 1. Mẫu nhỏ làm điểm đổi mạnh khi một nhãn sai.

## ⚠️ Lỗi thường gặp

| Dấu hiệu | Cách sửa |
|---|---|
| Nhãn dài bằng số từ nhưng logits dài bằng số token | In `word_ids` và căn bằng token đầu. |
| Một từ sinh ba thực thể | Chỉ đọc dự đoán ở token đầu và gom BIO trên từ. |
| Accuracy token cao nhưng sai địa danh nhiều | Chấm theo đúng biên và loại ở cấp thực thể. |
| Một span bị cắt ở mép | Báo số câu cắt và dùng cửa sổ hoặc chính sách loại đã chốt. |

## 🌍 Ứng dụng thực tế

- **Báo chí.** Tìm người và địa điểm để lập chỉ mục tin.
- **Chăm sóc khách hàng.** Đánh dấu tên sản phẩm và mã đơn cần xem lại.
- **Giáo dục.** Gắn tên môn học và đơn vị trong phản hồi đã xử lý định danh.

## 📝 Tóm tắt

- Gán BIO trên từ, căn nhãn bằng `word_ids`, đưa dự đoán về cùng đơn vị.
- Chấm khớp chính xác biên và loại, cộng TP/FP/FN qua các câu.
- Theo dõi nhãn chuyển tiếp sai và mẫu bị cắt.

```text
Từ + BIO → token con + nhãn căn → logits → BIO theo từ → span → F1
```

## ✅ Trắc nghiệm

### Nhớ và hiểu

1. NER trả thông tin gì?
   A. Nhãn một câu · B. Vị trí và loại thực thể · C. Bản dịch · D. Độ trễ

2. I-LOC có nghĩa gì?
   A. Mở địa danh · B. Ngoài thực thể · C. Tiếp tục địa danh · D. Đệm

3. Nhãn -100 dùng để làm gì?
   A. Bỏ vị trí khỏi loss mặc định · B. Mở một thực thể · C. Chỉ địa danh dài · D. Bỏ mọi token từ đầu

4. word_ids trả gì?
   A. ID dự đoán · B. Mã ký tự cuối · C. Điểm softmax · D. Chỉ số đơn vị nguồn cho mỗi token

### Vận dụng

5. word_ids là [None, 0, 0, 1, None], nhãn từ là [3, 0]. Căn first-subword ra sao?
   A. [-100, 3, 3, 0, -100] · B. [-100, 3, -100, 0, -100] · C. [3, 0] · D. [-100, 0, 3, 0, -100]

6. Hai thực thể thật, đoán hai, chỉ một khớp chặt. F1 là bao nhiêu?
   A. 0,5 · B. 1 · C. 0,25 · D. 0

7. Chuỗi B-LOC B-LOC tạo mấy thực thể?
   A. 0 · B. 1 · C. 2 · D. 3

8. Dự đoán Hà Nội là ORG, nhãn đúng là LOC. Tính thế nào?
   A. Một TP · B. Một FN · C. Một FP · D. Một FP và một FN

### Phân tích

9. Vì sao accuracy token có thể cao dù bỏ sót thực thể?
   A. Vì O chiếm đa số · B. Vì không có loss · C. Vì BIO có ba ký tự · D. Vì dùng GPU

10. Nếu cắt mất cuối một thực thể lúc suy luận, nên làm gì khi đánh giá?
   A. Chấm như đầy đủ · B. Bỏ dòng âm thầm · C. Ghi chính sách bỏ qua hoặc chia cửa sổ và báo số mẫu ảnh hưởng · D. Ép token cuối là I

## 🛠️ Thực hành

### Bài 1 – Sai biên và sai loại

Sau Ô 1, tạo một lần đoán thiếu “Nội” và một lần gán ORG cho “Hà Nội”. Xem tập span trước khi chấm cả hai.

```python
errors = [pred, ["B-PER", "O", "O", "B-ORG", "I-ORG"]]
# TODO: In span và F1 cho từng dãy dự đoán.
```

### Bài 2 – Đọc BIO trên dữ liệu thật

Đọc tám dòng đầu tập dev word-level của PhoNER_COVID19. Kiểm tra độ dài hai cột và mô tả hai thực thể nhiều từ. Gợi ý. Tính span bằng Ô 1. Dữ liệu dùng cho học tập hoặc nghiên cứu theo điều kiện của tác giả. [Kho chính thức PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19)

```python
from urllib.request import urlopen
# TODO: Đọc tám dòng JSON, rồi kiểm tra từng cặp words và tags.
```

### Bài 3 – Rà chuỗi BIO sai

Tạo bốn dãy để thử quy tắc xử lý nhãn I đứng đầu, I đổi loại giữa chừng và hai B liên tiếp. Nộp số nhãn sửa, span sau sửa và các ca đối chứng bạn dùng.

```python
cases = []
# TODO: Điền chuỗi, đếm nhãn I sai ngữ cảnh và đối chiếu span.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| B đánh dấu gì? | Từ đầu thực thể. |
| I khác loại đang mở xử lý sao? | Bài coi như mở span mới. |
| Token tiếp theo trong từ có label gì? | -100 khi dùng first-subword. |
| Đúng biên sai loại tính sao? | Một FP và một FN. |
| Đơn vị chấm của bài? | Thực thể theo biên từ và loại. |

## 🚀 Sang bài tiếp theo

[NLP3.5](bai_nlp3.05_trich_xuat_truong_va_quan_he.md) chuyển span thành trường có kiểu và ràng buộc. Hai số tìm thấy trong tin nhắn có cần hai tên trường khác nhau không?

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** NER trả span có loại. A là phân loại câu, C là dịch và D là phép đo.
2. **C.** I nối địa danh đang mở. A dùng B, B dùng O và D dùng cấu hình token.
3. **A.** Cross-entropy của mô hình bỏ vị trí -100. B và C là vai trò của BIO, D bỏ quá nhiều.
4. **D.** Nó căn token với từ đã tách. A, B và C thuộc đầu ra hoặc offset khác.
5. **B.** Chỉ giữ token đầu của từng từ. A lặp nhãn, C sai chiều, D đổi vị trí.
6. **A.** TP=1, FP=1, FN=1, cho F1=0,5. B đếm cả sai là đúng, C và D đếm thiếu.
7. **C.** Mỗi B mở một thực thể. A và B bỏ qua dấu mở, D đếm thừa.
8. **D.** Loại sai tạo một dự đoán thừa và một thực thể thật bỏ sót. A, B và C thiếu thống kê.
9. **A.** Đoán O đúng nhiều vị trí che lỗi. B, C, D không giải thích phân bố nhãn.
10. **C.** C làm rõ phạm vi và cách khôi phục. A, B, D gây điểm thiếu nhất quán.

### Lời giải thực hành

```python
import json
from itertools import islice
from urllib.request import urlopen

for error in [pred, ["B-PER", "O", "O", "B-ORG", "I-ORG"]]:
    print(sorted(spans(error)), entity_scores([gold], [error]))

repo = "https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19"
rev = "9af190aa76adcfad0a2d14fab9bcab2b252c9c2e"
with urlopen(f"{repo}/{rev}/data/word/dev_word.json", timeout=30) as response:
    rows = [json.loads(line) for line in islice(response, 8)]
for row in rows:
    assert len(row["words"]) == len(row["tags"])
    print([(start, end, kind) for start, end, kind in sorted(spans(row["tags"]))
           if end - start > 1])

def invalid_i(tags):
    bad, active = 0, None
    for tag in tags:
        prefix, _, kind = tag.partition("-")
        bad += prefix == "I" and active != kind
        active = None if prefix == "O" else kind
    return bad

for case in [
    ["I-LOC"], ["B-PER", "I-LOC"], ["B-LOC", "B-LOC"], ["B-LOC", "I-LOC"],
]:
    print(case, invalid_i(case), sorted(spans(case)))
```

Bài 1 cho F1 0,5 ở cả hai lỗi nhưng cơ chế sai khác nhau. Ở Bài 2, dùng các khoảng in ra để đọc các từ nguồn trong notebook. Bài 3 có số nhãn I sai lần lượt là 1, 1, 0, 0.
