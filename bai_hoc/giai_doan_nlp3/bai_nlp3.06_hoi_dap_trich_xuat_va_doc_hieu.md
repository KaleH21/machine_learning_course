# Bài NLP3.6 – Hỏi đáp trích xuất và đọc hiểu

Bài học kéo dài **2 buổi**. Buổi 1 chọn biên và nối token với đoạn gốc. Buổi 2 chạy checkpoint, chấm câu có đáp án và kiểm tra khả năng từ chối.

## 🎯 Mục tiêu bài học

Sau bài này bạn có thể…

- Mã hóa câu hỏi cùng ngữ cảnh và tìm các token thuộc ngữ cảnh.
- Chọn cặp vị trí đầu, cuối hợp lệ và trích đoạn gốc theo offset.
- Tính Exact Match và F1 theo token, kể cả khi có nhiều tham chiếu.
- Đánh giá riêng câu không có đáp án.

## 🔗 Ôn nhanh kiến thức cần có

- [NLP3.1](bai_nlp3.01_hugging_face_suy_luan_theo_lo.md) đọc logits và tokenizer.
- [NLP3.5](bai_nlp3.05_trich_xuat_truong_va_quan_he.md) giữ khoảng ký tự trỏ về nguồn.

## 🧩 Hai câu hỏi, một đoạn thông báo

“Thư viện mở lúc 8 giờ và đóng lúc 17 giờ vào ngày thường.” Nếu được hỏi giờ mở cửa, bạn có thể gạch chân một cụm. Nếu được hỏi mở mấy giờ vào Chủ nhật, cả hai con số trông có vẻ liên quan nhưng đoạn văn chưa nói. Bài học cần một cách trả lời cho từng trường hợp.

## 💡 Trực giác

Hãy đặt ngón tay trái vào đầu câu trả lời và ngón tay phải vào cuối. Hai ngón tay phải nằm trên cùng đoạn tài liệu và theo đúng thứ tự. Khi tài liệu không chứa câu trả lời, bạn có thể bỏ cả hai tay xuống để ghi “chưa đủ thông tin”.

## 📖 Chọn một đoạn con

### 📌 Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ví dụ |
|---|---|---|
| Extractive question answering | Hỏi đáp trích xuất | Trả “8 giờ” từ chính thông báo. |
| Context | Ngữ cảnh | Đoạn đi cùng câu hỏi khi mô hình tính điểm. |
| Start/End logits | Điểm thô vị trí đầu/cuối | Một điểm đầu và một điểm cuối ở mỗi token. |
| Offset mapping | Ánh xạ chỉ số ký tự | Cặp mốc để cắt câu trả lời từ chuỗi gốc. |
| No-answer | Không có đáp án | Câu Chủ nhật nhận chuỗi rỗng theo hợp đồng. |

Với `s` là vị trí token đầu và `e` là token cuối, điểm cặp là `start[s] + end[e]`. Chỉ xét token thuộc ngữ cảnh, `s ≤ e` và chiều dài `e − s + 1` nằm trong ngân sách đáp án. Ví dụ vị trí 7 có điểm đầu 2,3 và vị trí 8 có điểm cuối 1,7. Cặp (7, 8) dài hai token và có điểm 4,0. Nếu điểm hai biên tại CLS cộng lại là 4,5, chênh lệch là −0,5. Với ngưỡng 0, quy tắc minh họa trả rỗng. Các điểm này không có đơn vị. Ngưỡng cần chọn trên dev trước khi đo test.

Đối với đoạn dài, **sliding window (cửa sổ trượt)** cho phép tokenizer giữ câu hỏi và chia ngữ cảnh thành các cửa sổ có phần gối nhau. Mỗi cửa sổ trả ứng viên tốt nhất. Bài dùng chênh lệch với điểm rỗng của chính cửa sổ để chọn ứng viên toàn đoạn. Đây là quy tắc thực hành có thể so sánh trên dev. [Tài liệu Hugging Face về hỏi đáp](https://huggingface.co/docs/transformers/tasks/question_answering) · [Thẻ checkpoint XLM-R QA](https://huggingface.co/deepset/xlm-roberta-base-squad2)

### Chấm hai loại lỗi

**Exact Match (khớp chính xác)** bằng 1 khi hai chuỗi đã chuẩn hóa giống nhau, ngược lại bằng 0. Bài dùng NFC, casefold, bỏ dấu câu Unicode và tách theo khoảng trắng, giữ nguyên dấu thanh. **Token F1 (F1 theo token)** dùng số token chung có tính số lần lặp. Nếu `k` là số token chung, `m` là số token dự đoán và `n` là số token tham chiếu, điểm là `2k / (m + n)`. “lúc 8 giờ” và “8 giờ” có `k=2`, `m=3` và `n=2`. EM bằng 0, F1 bằng 0,8. Cả hai rỗng cho điểm 1. Với nhiều đáp án tham chiếu, lấy điểm tốt nhất cho từng thước đo. Đây là chuẩn hóa công bố trong bài, khi báo điểm benchmark hãy dùng bộ chấm chính thức của benchmark đó.

## 💻 Thực hành trên Colab

Dữ liệu chính do bài tự tạo, thứ tự cố định. Checkpoint đa ngôn ngữ được huấn luyện cho SQuAD 2.0. Kết quả trên câu tiếng Việt là ví dụ chuyển giao. Máy tải khoảng 1,1 GB trọng số. Chọn GPU nếu có.

### Ô 0 – Cài thư viện

```python
%pip install -q "transformers==4.57.6" "sentencepiece==0.2.0" "datasets==4.5.0"
```

### Ô 1 – Tự viết EM và F1

Sau Ô 0, chạy ví dụ tính tay và ca rỗng.

```python
from collections import Counter
from unicodedata import category, normalize

def normalized_tokens(text):
    text = normalize("NFC", text).casefold()
    return "".join(
        " " if category(ch).startswith("P") else ch for ch in text
    ).split()

def answer_scores(pred, references):
    predicted = normalized_tokens(pred)
    exact, f1 = [], []
    for ref in references or [""]:
        expected = normalized_tokens(ref)
        exact.append(float(predicted == expected))
        common = sum((Counter(predicted) & Counter(expected)).values())
        total = len(predicted) + len(expected)
        f1.append(2 * common / total if total else 1.0)
    return max(exact), max(f1)

print(answer_scores("lúc 8 giờ", ["8 giờ"]))
print(answer_scores("", []))
```

```text
(0.0, 0.8)
(1.0, 1.0)
```

### Ô 2 – Nạp tokenizer và mô hình

Sau Ô 0, chọn phiên bản để tái lập. Tokenizer nhanh phục vụ `offset_mapping` và `sequence_ids`.

```python
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL_ID = "deepset/xlm-roberta-base-squad2"
MODEL_REV = "a5fab9908c8d856e8c583fd41ba6d92444e46477"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
model = AutoModelForQuestionAnswering.from_pretrained(
    MODEL_ID, revision=MODEL_REV, use_safetensors=True
).to(device).eval()
print(type(model).__name__, tokenizer.is_fast)
```

```text
XLMRobertaForQuestionAnswering True
```

### Ô 3 – Chọn đoạn hợp lệ

Sau Ô 2, đưa câu hỏi và văn bản vào tokenizer. `sequence_ids` bằng 1 là phần ngữ cảnh. So từng cặp đầu–cuối hợp lệ trong một cửa sổ. Lấy offset đầu của token đầu và offset cuối của token cuối. Ví dụ dùng câu hỏi ngắn đủ chỗ cho ngữ cảnh trong 128 token.

```python
@torch.inference_mode()
def best_answer(question, context, threshold=0.0):
    encoded = tokenizer(
        question, context, truncation="only_second", max_length=128,
        stride=32, padding=True, return_overflowing_tokens=True,
        return_offsets_mapping=True, return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping").tolist()
    encoded.pop("overflow_to_sample_mapping")
    device_inputs = {key: value.to(device) for key, value in encoded.items()}
    output = model(**device_inputs)
    best = None
    for row, row_offsets in enumerate(offsets):
        sequence = encoded.sequence_ids(row)
        context_ids = [i for i, seq in enumerate(sequence) if seq == 1]
        starts = output.start_logits[row].tolist()
        ends = output.end_logits[row].tolist()
        cls = encoded["input_ids"][row].tolist().index(tokenizer.cls_token_id)
        null_score = starts[cls] + ends[cls]
        for j, first in enumerate(context_ids):
            for last in context_ids[j:j + 24]:
                margin = starts[first] + ends[last] - null_score
                start, end = row_offsets[first][0], row_offsets[last][1]
                if end > start and (best is None or margin > best[0]):
                    best = (margin, start, end)
    if best is None or best[0] <= threshold:
        return "", None
    _, start, end = best
    return context[start:end], (start, end)

context = "Thư viện mở lúc 8 giờ và đóng lúc 17 giờ vào ngày thường."
text, span = best_answer("Thư viện mở lúc mấy giờ?", context)
print(repr(text), span)
assert span is None or context[slice(*span)] == text

# Kiểm tra riêng quy trình ánh xạ trên một câu tiếng Anh tự tạo.
control = "The library opens at 8 a.m. and closes at 5 p.m."
print(best_answer("What time does the library open?", control))
```

Đầu ra là chuỗi con cùng cặp mốc ký tự, hoặc chuỗi rỗng với span `None`. Kết quả mẫu trên CPU trả `'' None` cho câu tiếng Việt và `(' 8 a.m.', (20, 27))` cho câu kiểm soát. Offset có thể giữ khoảng trắng liền trước nếu đó là một phần của token. Hai tensor điểm đầu và cuối có cùng shape với `input_ids`, gồm số cửa sổ và số token mỗi cửa sổ.

### Ô 4 – Báo riêng hai nhóm

Sau Ô 1 và Ô 3, chấm hai câu có đáp án và một câu không đáp án. Giữ ngưỡng 0 đã chốt cho minh họa.

```python
examples = [
    ("Thư viện mở lúc mấy giờ?", ["8 giờ", "lúc 8 giờ"]),
    ("Thư viện đóng lúc mấy giờ?", ["17 giờ", "lúc 17 giờ"]),
    ("Thư viện mở mấy giờ vào Chủ nhật?", []),
]
groups = {"có đáp án": [], "không đáp án": []}
for question, references in examples:
    prediction, _ = best_answer(question, context)
    scores = answer_scores(prediction, references)
    group = "có đáp án" if references else "không đáp án"
    groups[group].append(scores)
    print(question, repr(prediction), scores)

for name, scores in groups.items():
    em = sum(a for a, _ in scores) / len(scores)
    f1 = sum(b for _, b in scores) / len(scores)
    print(name, len(scores), round(em, 3), round(f1, 3))
```

Kết quả mẫu trên CPU với ngưỡng 0.

```text
Thư viện mở lúc mấy giờ? '' (0.0, 0.0)
Thư viện đóng lúc mấy giờ? '' (0.0, 0.0)
Thư viện mở mấy giờ vào Chủ nhật? ' 8 giờ' (0.0, 0.0)
có đáp án 2 0.0 0.0
không đáp án 1 0.0 0.0
```

Ở hai câu đầu, mô hình bỏ sót bằng chứng. Ở câu Chủ nhật, mô hình trích đúng một đoạn có trong văn bản nhưng đoạn đó nói về ngày thường. Lỗi này cho thấy từng cặp đầu–cuối còn phải phù hợp câu hỏi. Ba mẫu chỉ minh họa hai cơ chế lỗi. Dùng bài tập UIT-ViQuAD 2.0 để thử trên văn bản thật.

## ⚠️ Lỗi thường gặp

| Dấu hiệu | Cách sửa |
|---|---|
| Mô hình trả chữ nằm trong câu hỏi | Chỉ xét token có `sequence_ids` bằng 1. |
| Biên đầu nằm sau biên cuối | Tìm cặp hợp lệ cùng lúc và giới hạn chiều dài đáp án. |
| Offset lệch ký tự tiếng Việt | Dùng offset và context gốc cùng phiên mã hóa. |
| Nhiều câu sai vì chứng cứ nằm cuối | Kiểm tra độ dài, cửa sổ trượt và phần gối. |
| Mô hình trả đoạn cho câu thiếu căn cứ | Chọn ngưỡng trên dev và báo nhóm không đáp án riêng. |

## 🌍 Ứng dụng thực tế

- **Giáo dục.** Tìm thời hạn nộp bài trong đề cương đã cung cấp.
- **Dịch vụ khách hàng.** Trích điều kiện đổi trả từ chính sách.
- **Tra cứu nội bộ.** Lấy số hiệu hoặc ngày công bố kèm vị trí nguồn.

## 📝 Tóm tắt

- Tìm cặp biên hợp lệ trong các token ngữ cảnh.
- Dùng offset lấy đúng đoạn gốc và quy tắc ngưỡng để quyết định rỗng.
- Báo EM, F1 và support riêng cho hai loại câu hỏi.

```text
Câu hỏi + ngữ cảnh → biên token → offset → câu trả lời/rỗng → EM, F1
```

## ✅ Trắc nghiệm

### Nhớ và hiểu

1. Hỏi đáp trích xuất trả chuỗi ở đâu?
   A. Trong đoạn ngữ cảnh · B. Từ từ điển ngoài · C. Từ nhãn cảm xúc · D. Từ tập train bất kỳ

2. Offset dùng để làm gì?
   A. Chọn epoch · B. Lấy lại đoạn ký tự gốc · C. Đổi câu hỏi · D. Đo độ trễ

3. Điều kiện cho chỉ số đầu và cuối token là gì?
   A. Đầu lớn hơn cuối · B. Hai token phải ở câu hỏi · C. Đầu không lớn hơn cuối · D. Luôn bằng nhau

4. EM là viết tắt của gì?
   A. Encoder Metric · B. Expected Margin · C. Entity Mapping · D. Exact Match

### Vận dụng

5. Gold là '8 giờ', mô hình trả 'lúc 8 giờ'. Token F1 bằng bao nhiêu?
   A. 0,8 · B. 1 · C. 0,5 · D. 0

6. Token đầu thuộc câu hỏi và có điểm cao. Làm gì?
   A. Chọn luôn · B. Loại khỏi các biên ứng viên · C. Tăng điểm · D. Nối vào context

7. Một câu có hai đáp án đúng được gán. Bài chấm ra sao?
   A. Chỉ lấy đáp án cuối · B. Lấy trung bình số ký tự · C. Lấy EM và F1 tốt nhất với từng tham chiếu · D. Gộp hai đáp án thành một

8. Trong bài, ngưỡng 0 và điểm span trừ CLS là -2. Đầu ra là gì?
   A. Span dài nhất · B. Token CLS dạng chữ · C. Câu hỏi · D. Chuỗi rỗng

### Phân tích

9. Vì sao báo riêng câu không có đáp án?
   A. Để thấy mô hình có từ chối đúng hay không · B. Để tăng số token · C. Để bỏ mọi lỗi · D. Để thay EM bằng thời gian

10. Đáp án thường nằm sau token 128. Có nên tăng ngưỡng từ chối trước không?
   A. Có, càng cao càng tốt · B. Ưu tiên kiểm tra cửa sổ ngữ cảnh rồi hiệu chỉnh trên dev · C. Luôn hỏi lại người gán nhãn · D. Cắt câu hỏi còn một chữ

## 🛠️ Thực hành

### Bài 1 – Tính tay và kiểm tra

Sau Ô 1, chấm “17 giờ” với tham chiếu “lúc 17 giờ”, rồi chấm với hai tham chiếu. Tính trước số token chung, sau đó chạy hàm.

```python
text = "17 giờ"
# TODO: Chấm với một tham chiếu và hai tham chiếu.
```

### Bài 2 – Thử dữ liệu đọc hiểu thật

Dùng bốn câu đầu của mỗi nhóm trong tập validation UIT-ViQuAD 2.0. Giữ ID, context và danh sách tham chiếu. Báo lỗi riêng từng nhóm. Gợi ý. Dùng `is_impossible` để nhận diện câu không đáp án. [Bài báo UIT-ViQuAD 2.0](https://arxiv.org/abs/2203.11400) · [Bản dữ liệu trên Hub](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0)

```python
from datasets import load_dataset
# TODO: Nạp validation theo phiên bản, chọn bốn dòng cho mỗi nhóm rồi chấm.
```

### Bài 3 – Thử cửa sổ và từ chối

Tạo ba ngữ cảnh dài, đặt bằng chứng gần mép hoặc bỏ bằng chứng. Nộp vị trí nguồn, EM/F1, ngưỡng đã chọn và một ví dụ từ chối sai hoặc trả lời sai nếu có. Tách ví dụ chọn ngưỡng khỏi ví dụ báo điểm.

```python
long_cases = []
# TODO: Tạo ca dài và ghi kết quả với ngưỡng đã chốt.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Ngữ cảnh là gì? | Văn bản chứa bằng chứng. |
| Đầu và cuối cắt thế nào? | Mốc ký tự cuối là biên loại trừ. |
| EM kiểm tra gì? | Khớp toàn chuỗi đã chuẩn hóa. |
| Token F1 dùng gì cho từ lặp? | Số lần xuất hiện chung. |
| Khi nào chấm riêng câu rỗng? | Khi dữ liệu nhận diện được câu không có đáp án. |

## 🚀 Sang bài tiếp theo

[NLP3.7](bai_nlp3.07_dich_may_va_tom_tat.md) chuyển sang tác vụ sinh. Khi đầu ra có thể viết lại bằng từ khác, EM còn phản ánh tốt chất lượng không?

## 🔒 Đáp án

### Trắc nghiệm

1. **A.** Câu trả lời là đoạn con của context hoặc rỗng. B, C và D không phải nguồn trích xuất của bài.
2. **B.** Offset ánh xạ token sang ký tự. A, C và D thuộc bước khác.
3. **C.** Đoạn có từ một token trở lên và thuộc context. A đảo biên, B sai vùng, D chỉ cho một token.
4. **D.** EM đo khớp chính xác sau chuẩn hóa. Ba tên còn lại không phải thước đo ở bài.
5. **A.** Hai token chung cho 2×2/(2+3)=0,8. B đòi đủ khớp, C và D đếm sai.
6. **B.** Chỉ xét token context. A, C, D giữ ứng viên ngoài vùng cho phép.
7. **C.** Mỗi tham chiếu đều là cách trả hợp lệ. A bỏ lựa chọn, B và D thay quy tắc chấm.
8. **D.** Biên điểm chưa qua ngưỡng nên trả rỗng. A, B và C không theo quy tắc.
9. **A.** A phát hiện mô hình cứ trả đoạn dù thiếu căn cứ. B, C và D không đo khả năng từ chối.
10. **B.** Chỉ hiệu chỉnh khi bằng chứng đã có cơ hội vào mô hình. A, C và D chưa xử lý phạm vi cửa sổ.

### Lời giải thực hành

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

print(answer_scores("17 giờ", ["lúc 17 giờ"]))
print(answer_scores("17 giờ", ["lúc 17 giờ", "17 giờ"]))

qa_path = hf_hub_download(
    "taidng/UIT-ViQuAD2.0", "data/validation-00000-of-00001.parquet",
    repo_type="dataset", revision="406f09a45cc106a8f7b7fd0c25078883fe58cb1f",
)
validation = load_dataset("parquet", data_files=qa_path, split="train")
by_group = {True: [], False: []}
for row in validation:
    impossible = row["is_impossible"]
    scores = by_group[impossible]
    if len(scores) == 4:
        continue
    refs = [] if impossible else row["answers"]["text"]
    pred, span = best_answer(row["question"], row["context"])
    scores.append(answer_scores(pred, refs))
    print(row["id"], impossible, repr(pred), span, scores[-1])
    if all(len(group) == 4 for group in by_group.values()):
        break
for impossible, scores in by_group.items():
    means = tuple(sum(values) / len(scores) for values in zip(*scores))
    print(impossible, len(scores), means)

tail = "Thư viện mở lúc 8 giờ."
long_context = "Khuôn viên có nhiều cây xanh. " * 45 + tail
question = "Thư viện mở lúc mấy giờ?"
print(best_answer(question, long_context, threshold=0.0))
# Tạm bỏ ngưỡng chỉ để xem ứng viên của bộ đọc.
print(best_answer(question, long_context, threshold=float("-inf")))
```

Bài 1 cho EM 0 và F1 0,8, sau đó cả hai đạt 1. Bài 2 in nhóm `True` cho câu không đáp án. Lần chạy mẫu đạt EM và F1 bằng 1,0 với bốn câu không đáp án, và 0,25 với bốn câu có đáp án. Đọc các ID lỗi trong tập validation để kiểm tra đoạn nguồn. Ở Bài 3, ngưỡng 0 cho đầu ra rỗng. Khi xem ứng viên trước ngưỡng, mô hình đã tìm được “ 8 giờ” ở mốc `(1365, 1371)`. Dịch vị trí bằng chứng và tạo thêm ca rỗng, rồi chọn ngưỡng trên tập dev riêng trước khi chấm.
