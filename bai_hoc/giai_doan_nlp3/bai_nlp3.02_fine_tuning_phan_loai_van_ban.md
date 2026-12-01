# Bài NLP3.2 – Fine-tuning cho phân loại văn bản

Bài học kéo dài **2 buổi**. Buổi 1 dựng mốc TF-IDF và tinh chỉnh encoder. Buổi 2 chấm cùng tập test, đo độ trễ và đọc lỗi.

## 🎯 Mục tiêu bài học

Sau bài này bạn có thể…

- Tạo một tập thực hành cố định từ ba tập chia UIT-VSFC và kiểm tra trùng.
- Tinh chỉnh lớp cuối encoder và đầu phân loại bằng PyTorch.
- Chọn epoch theo macro-F1 trên validation.
- So macro-F1 và độ trễ của TF-IDF và Transformer trên cùng tập test.

## 🔗 Ôn nhanh kiến thức cần có

- [NLP3.1](bai_nlp3.01_hugging_face_suy_luan_theo_lo.md) hướng dẫn nạp tokenizer, logits và mặt nạ.
- [NLP1.8](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md) dựng phân loại cảm xúc cơ sở.
- [Bài 3.9](../giai_doan_3/bai_3.09_pytorch_training_loop.md) giải thích forward, backward và optimizer.

## 🧩 Phỏng vấn thử

Nhóm tuyển dụng hỏi bạn có thể cải thiện mốc TF-IDF cho phản hồi sinh viên hay không. Bạn có một mô hình ngôn ngữ đa ngôn ngữ nhưng chưa có đầu phân loại cảm xúc. Hãy xác định ba thứ cần bàn giao trước khi đề xuất thay mốc đang dùng. Đó là điểm trên cùng dữ liệu, thời gian xử lý và ví dụ mô hình mới vẫn sai.

## 💡 Trực giác

Một người đã đọc nhiều văn bản có vốn từ và cách hiểu câu. Khi học chấm phản hồi, người đó cần tập phân biệt “khó hiểu” với “không quá khó hiểu”. Bạn cho người học xem câu đã gán nhãn và sửa theo từng lượt. Một nhóm phản hồi khác đóng vai trò bài thi thử, giúp chọn thời điểm dừng.

## 📖 Từ mô hình nền đến bộ phân loại

### 📌 Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ví dụ |
|---|---|---|
| Pretrained encoder | Bộ mã hóa đã tiền huấn luyện | DistilBERT đã học biểu diễn câu trước khi học nhãn UIT-VSFC. |
| Classification head | Đầu phân loại | Chuyển biểu diễn một câu thành ba logit cảm xúc. |
| Fine-tuning | Tinh chỉnh | Cập nhật trọng số của đầu phân loại và lớp Transformer cuối bằng nhãn mới. |
| Layer freezing | Đóng băng lớp | Giữ các lớp dưới để giảm phần gradient cần lưu trên Colab. |
| Macro-F1 | F1 trung bình theo lớp | Mỗi lớp tích cực, tiêu cực và trung tính đóng góp bằng nhau. |
| Latency | Độ trễ | Số mili giây từ lúc đưa câu vào đến khi có nhãn. |

**Cross-entropy (mất mát entropy chéo)** phạt khi điểm softmax của lớp đúng thấp. Với một mẫu, nếu `p` là giá trị softmax của lớp thật thì mất mát là `−ln(p)`, trong đó `ln` là logarit tự nhiên. Nếu `p = 0,5`, mất mát khoảng 0,693. Nếu `p = 0,25`, mất mát khoảng 1,386. Mất mát không có đơn vị. PyTorch nhận trực tiếp logits và chỉ số lớp thật rồi tính các bước này.

F1 kết hợp precision và recall theo công thức `2PR / (P + R)`, với `P` là tỷ lệ dự đoán lớp đó đúng và `R` là tỷ lệ mẫu thật của lớp được tìm thấy. Ví dụ `P = 0,5` và `R = 1` cho F1 khoảng 0,667. Nếu ba lớp có F1 0,8, 0,7 và 0,3 thì macro-F1 là 0,6. Các điểm nằm trong khoảng 0 đến 1.

```text
Train → học TF-IDF hoặc cập nhật Transformer
Validation → chọn epoch Transformer
Test cố định → so hai cấu hình đã chốt
```

Bài dùng DistilBERT đa ngôn ngữ, một encoder sáu lớp có sẵn trọng số tiền huấn luyện. Đầu phân loại cảm xúc được khởi tạo mới. Ta chỉ mở lớp encoder cuối và đầu phân loại để giảm chi phí thực hành. [Thẻ DistilBERT đa ngôn ngữ](https://huggingface.co/distilbert/distilbert-base-multilingual-cased)

## 💻 Thực hành trên Colab

Chọn GPU nếu có. CPU chạy được nhưng chậm hơn. Lần đầu tải khoảng nửa GB trọng số. Phiên bản dữ liệu được ghim như ở NLP3.1. Các ID giữ thứ tự sau khi lấy mẫu. Seed cố định giúp lặp lại cách chọn dòng. Với phần huấn luyện, GPU, phiên bản PyTorch và kernel có thể làm điểm thay đổi.

### Ô 0 – Cài thư viện

Chạy trong phiên mới. Kết quả dự kiến là các gói cài thành công.

```python
%pip install -q "transformers==4.57.6" "datasets==4.5.0" "scikit-learn==1.6.1"
```

### Ô 1 – Nạp và cố định ba tập con

Sau Ô 0, lấy 48 câu mỗi lớp cho train, 16 cho validation và 24 cho test. Bỏ bản trùng theo khóa NFC, chữ thường hóa bằng casefold và gộp khoảng trắng. Xét test trước để giữ nguyên các bản đại diện của test. Việc so khóa chỉ để kiểm tra trùng. Văn bản đưa vào mô hình giữ nguyên.

```python
from random import Random
from unicodedata import normalize

from datasets import load_dataset
from huggingface_hub import hf_hub_download

SEED = 42
DATA_ID = "uitnlp/vietnamese_students_feedback"
DATA_REV = "2d76906157232f87e9883fa37ebfc91ffdee1f83"
LABELS = ["negative", "neutral", "positive"]

def make_splits():
    seen = set()
    splits = {}
    for split, quota in [("test", 24), ("validation", 16), ("train", 48)]:
        path = hf_hub_download(
            DATA_ID, f"default/{split}/0000.parquet",
            repo_type="dataset", revision=DATA_REV,
        )
        dataset = load_dataset("parquet", data_files=path, split="train")
        order = list(range(len(dataset)))
        Random(SEED).shuffle(order)
        counts = [0] * len(LABELS)
        rows = []
        for i in order:
            row = dataset[i]
            y = row["sentiment"]
            text = row["sentence"]
            key = " ".join(normalize("NFC", text).casefold().split())
            if counts[y] == quota or not key or key in seen:
                continue
            counts[y] += 1
            seen.add(key)
            rows.append((f"{split}:{i}", text, y))
            if counts == [quota] * len(LABELS):
                break
        assert counts == [quota] * len(LABELS), (split, counts)
        splits[split] = rows
    return splits

splits = make_splits()
for split in ("train", "validation", "test"):
    print(split, len(splits[split]))
```

```text
train 144
validation 48
test 72
```

Tập con cân bằng để dễ thấy lỗi từng lớp. Tỷ lệ nhãn này khác phân bố gốc. Khi báo cáo, ghi rõ phạm vi tập con và kiểm tra trùng gần hoặc theo nguồn nếu dữ liệu có nhóm. [Thẻ UIT-VSFC và nhãn](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)

### Ô 2 – Fit mốc TF-IDF

Sau Ô 1, dùng n-gram ký tự độ dài 3 đến 5 và Logistic Regression. Tập validation và test chưa đi qua bước fit.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline

def unpack(rows):
    return [row[1] for row in rows], [row[2] for row in rows]

def macro_f1(gold, pred):
    return f1_score(
        gold, pred, labels=range(3), average="macro", zero_division=0
    )

baseline = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5)),
    LogisticRegression(max_iter=500, random_state=SEED),
)
baseline.fit(*unpack(splits["train"]))
texts, gold = unpack(splits["validation"])
print("TF-IDF validation:", round(macro_f1(gold, baseline.predict(texts)), 3))
```

Kết quả mẫu trên CPU.

```text
TF-IDF validation: 0.662
```

### Ô 3 – Định nghĩa vòng lặp tinh chỉnh

Sau Ô 2, khai báo hàm dùng lại trong NLP3.3. Mỗi bước huấn luyện nhận tensor đầu vào dạng `(B, L)` với `B` là số câu và `L` là số token sau đệm. Nhãn có shape `(B,)`. Hàm chọn trạng thái tốt nhất theo validation.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = "distilbert/distilbert-base-multilingual-cased"
MODEL_REV = "45c032ab32cc946ad88a166f7cb282f58c753c2e"
LIMIT, BATCH_SIZE = 64, 8

def raw_text(text):
    return text

def classify(model, tokenizer, texts, prepare=raw_text, batch_size=BATCH_SIZE):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = [prepare(text) for text in texts[start:start + batch_size]]
            inputs = tokenizer(
                batch, padding=True, truncation=True, max_length=LIMIT,
                return_tensors="pt",
            ).to(DEVICE)
            predictions.extend(model(**inputs).logits.argmax(-1).tolist())
    return predictions

def fit_encoder(model_id, revision, prepare=raw_text, epochs=2):
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=3,
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    ).to(DEVICE)
    # Đóng băng encoder rồi mở lớp cuối cùng.
    encoder = model.base_model
    encoder.requires_grad_(False)
    layers = (
        encoder.transformer.layer if model.config.model_type == "distilbert"
        else encoder.encoder.layer
    )
    layers[-1].requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-5)
    train_x, train_y = unpack(splits["train"])
    val_x, val_y = unpack(splits["validation"])

    best_score = -1
    for epoch in range(epochs):
        model.train()
        order = list(range(len(train_x)))
        Random(SEED + epoch).shuffle(order)
        for start in range(0, len(order), BATCH_SIZE):
            ids = order[start:start + BATCH_SIZE]
            inputs = tokenizer(
                [prepare(train_x[i]) for i in ids],
                padding=True, truncation=True, max_length=LIMIT,
                return_tensors="pt",
            ).to(DEVICE)
            labels = torch.tensor([train_y[i] for i in ids], device=DEVICE)
            optimizer.zero_grad()
            loss = model(**inputs, labels=labels).loss
            loss.backward()
            optimizer.step()

        score = macro_f1(val_y, classify(model, tokenizer, val_x, prepare))
        print("Epoch", epoch + 1, "validation macro-F1", round(score, 3))
        if score > best_score:
            best_score = score
            best_weights = [p.detach().cpu().clone() for p in trainable]

    with torch.no_grad():
        for param, saved in zip(trainable, best_weights):
            param.copy_(saved)
    return model, tokenizer
```

Ô này chỉ định nghĩa hàm. Cảnh báo đầu phân loại khởi tạo mới ở ô chạy kế tiếp là dự kiến.

### Ô 4 – Huấn luyện Transformer

Sau Ô 3, chạy hai epoch. Ghi điểm validation từng epoch. Mô hình giữ epoch có điểm cao nhất. Khi hòa điểm, giữ epoch xuất hiện trước.

```python
model, tokenizer = fit_encoder(MODEL_ID, MODEL_REV)
print("Thiết bị:", DEVICE)
```

Kết quả mẫu trên CPU với PyTorch 2.6.0. Điểm có thể khác giữa các phiên.

```text
Epoch 1 validation macro-F1 0.28
Epoch 2 validation macro-F1 0.719
Thiết bị: cpu
```

### Ô 5 – Chấm test và đo độ trễ

Sau Ô 4, đo cùng thứ tự câu, batch bằng 1, bỏ lần chạy làm nóng. Hàm đo gồm tiền xử lý, mô hình và trả nhãn. Với CUDA, đồng bộ trước và sau mỗi lượt. Báo trung vị trên hai lượt qua cùng 72 câu.

```python
from statistics import median
from time import perf_counter

def median_ms(predict_one, texts, use_cuda=False):
    for text in texts[:8]:
        predict_one(text)
    durations = []
    for _ in range(2):
        for text in texts:
            if use_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            predict_one(text)
            if use_cuda:
                torch.cuda.synchronize()
            durations.append((perf_counter() - start) * 1000)
    return median(durations)

test_x, test_y = unpack(splits["test"])
base_pred = baseline.predict(test_x)
model_pred = classify(model, tokenizer, test_x, batch_size=1)
print("TF-IDF macro-F1:", round(macro_f1(test_y, base_pred), 3))
print("Transformer macro-F1:", round(macro_f1(test_y, model_pred), 3))
print("TF-IDF ms/câu trên CPU:", round(median_ms(
    lambda text: baseline.predict([text]), test_x
), 3))
print("Transformer ms/câu trên", DEVICE, ":", round(median_ms(
    lambda text: classify(model, tokenizer, [text]),
    test_x, DEVICE.type == "cuda",
), 3))
print(classification_report(
    test_y, model_pred, labels=range(3), target_names=LABELS, zero_division=0
))
```

Một lần chạy trên CPU với bốn luồng cho kết quả dưới đây. Độ trễ phụ thuộc máy và tải nền.

```text
TF-IDF macro-F1: 0.752
Transformer macro-F1: 0.706
TF-IDF ms/câu trên CPU: 0.93
Transformer ms/câu trên cpu : 45.686
```

Trong lần chạy này, mốc TF-IDF đạt macro-F1 cao hơn và xử lý từng câu nhanh hơn. Báo cáo theo lớp còn cho thấy recall trung tính của Transformer là 0,58. Khi hai mô hình chạy trên thiết bị khác nhau, ghi rõ điều đó khi diễn giải độ trễ. Mở các dòng sai sau khi cấu hình đã chốt.

## ⚠️ Lỗi thường gặp

| Dấu hiệu | Cách sửa |
|---|---|
| Điểm cao bất thường | Kiểm tra trùng và xác nhận TF-IDF chỉ fit trên train. |
| Loss đứng yên | Kiểm tra head còn gradient, nhãn là chỉ số từ 0 đến 2 và đã gọi optimizer. |
| Độ trễ GPU rất nhỏ rồi dao động lớn | Làm nóng, đồng bộ CUDA và ghi phạm vi đo. |
| Trung tính yếu dù tổng điểm cao | Xem precision, recall và support riêng, đọc câu nói sự kiện hoặc gợi ý. |

## 🌍 Ứng dụng thực tế

- **Giáo dục.** So hai bộ phân loại phản hồi trước khi tích hợp vào báo cáo môn học.
- **Thương mại điện tử.** Đo tốc độ xử lý đánh giá và đọc lỗi với câu khen một mặt, chê mặt khác.
- **Hỗ trợ kỹ thuật.** Đọc nhóm câu có phủ định hoặc thuật ngữ tiếng Anh trước khi ưu tiên ticket.

## 📝 Tóm tắt

- Fit trên train, chọn epoch trên validation và chấm cùng test đã chốt.
- Đóng băng phần dưới và tinh chỉnh lớp cuối cùng đầu phân loại.
- Đọc macro-F1, lỗi từng lớp và độ trễ trong điều kiện đo cụ thể.

```text
Cùng ID → hai mô hình → nhãn + thời gian → macro-F1 + lỗi theo lớp
```

## ✅ Trắc nghiệm

### Nhớ và hiểu

1. Fine-tuning thay đổi gì?
   A. Từ điển nhãn · B. Trọng số được mở khóa · C. Tập test · D. Số cột dữ liệu

2. Validation được dùng ở bước nào?
   A. Fit TF-IDF · B. Đo cuối cùng · C. Chọn epoch · D. Tạo nhãn

3. Macro-F1 trung bình theo đơn vị nào?
   A. Lớp · B. Token · C. Batch · D. Thời gian

4. Hai mô hình cần chấm trên đâu để đối chiếu?
   A. Hai miền khác nhau · B. Train của từng bên · C. Dòng thuận lợi · D. Cùng các ID test

### Vận dụng

5. Ba lớp có F1 là 0,8, 0,7 và 0,3. Macro-F1 bằng bao nhiêu?
   A. 0,8 · B. 0,6 · C. 0,7 · D. 1,8

6. Shape logits là (8, 3). Nhãn đích kiểu số nguyên có shape nào?
   A. (8,) · B. (3,) · C. (8, 3, 1) · D. (1,)

7. Train và test chứa hai câu giống nhau sau chuẩn hóa. Xử lý trước khi fit thế nào?
   A. Đưa cả hai vào train · B. Xáo test rồi giữ trùng · C. Giữ test, loại bản trùng khỏi train · D. Tăng epoch

8. Đo CUDA mà không đồng bộ, điều gì có thể xảy ra?
   A. Macro-F1 tăng · B. Token dài gấp đôi · C. Test bị đổi · D. Đồng hồ dừng trước khi GPU tính xong

### Phân tích

9. Điểm train tăng, điểm validation giảm. Giữ bản nào?
   A. Bản validation tốt nhất đã chọn · B. Epoch cuối luôn luôn · C. Bản test tốt nhất · D. Bản lớn nhất

10. Mô hình A nhanh hơn khi xử lý một câu. Có thể kết luận gì?
   A. A nhanh hơn mọi batch · B. A chính xác hơn · C. A nhanh hơn trong điều kiện đo · D. A dùng ít RAM hơn

## 🛠️ Thực hành

### Bài 1 – Đối chiếu shape

Sau Ô 4, lấy ba câu validation. Mã hóa rồi in shape đầu vào và logits. Gợi ý. Dùng chế độ đánh giá và đếm hàng theo số câu.

```python
sample, _ = unpack(splits["validation"][:3])
# TODO: Mã hóa rồi in shape input_ids và logits.
```

### Bài 2 – Đọc lỗi thật

Sau Ô 4, đối chiếu lỗi trung tính của hai mô hình trên validation UIT-VSFC. Gợi ý. Chỉ lấy nhãn thật 1 và in ID của từng dòng sai.

```python
val_x, val_y = unpack(splits["validation"])
# TODO: Đếm lỗi nhãn trung tính của mỗi mô hình trên cùng các ID.
```

### Bài 3 – Đo độ trễ lặp lại

Sau Ô 5, thiết kế phép đo batch 1 trên validation. Nộp hai trung vị cho mỗi mô hình, kích thước lô, thiết bị, phạm vi đo và nhận xét biến thiên.

```python
repeated = []
# TODO: Điền giao thức và lưu kết quả hai lần đo.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Macro-F1 cho lớp hiếm trọng số gì? | Bằng trọng số các lớp khác. |
| Fit tokenizer TF-IDF ở đâu? | Chỉ trên train. |
| Mỗi logit đại diện gì? | Điểm thô cho một lớp. |
| Khi nào giữ epoch? | Khi macro-F1 validation cao nhất. |
| Độ trễ trong bài có đơn vị gì? | Mili giây mỗi câu. |

## 🚀 Sang bài tiếp theo

[Trong NLP3.3](bai_nlp3.03_mo_hinh_tieng_viet_va_da_ngon_ngu.md), thử cùng quy trình với PhoBERT. Vì sao phép so cần giữ nguyên từng ID dù mỗi mô hình cần cách chuẩn bị văn bản riêng?

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Optimizer cập nhật tham số khả huấn. A, C và D là thành phần dữ liệu hoặc cấu hình.
2. **C.** Validation chọn epoch. A dùng train, B dùng test và D do quy trình gán nhãn.
3. **A.** Mỗi lớp có một F1 đóng góp ngang nhau. B, C và D không phải các lớp.
4. **D.** D giữ nguyên mẫu đánh giá. A, B và C làm thay đổi dữ liệu so sánh.
5. **B.** Tổng 1,8 chia ba ra 0,6. A và C là điểm từng lớp, D chưa chia.
6. **A.** Mỗi câu có một chỉ số lớp. B dùng số lớp, C thêm chiều và D chỉ có một nhãn.
7. **C.** C giữ mẫu kiểm tra và loại sao chép từ train. A phá tập test, B và D giữ rò rỉ.
8. **D.** Lệnh GPU có thể bất đồng bộ. A, B và C không do đồng hồ gây ra.
9. **A.** A dùng tín hiệu chưa fit. B bỏ qua quá khớp, C dùng test để chọn và D thiếu tiêu chí.
10. **C.** C giới hạn kết luận theo điều kiện đo. A, B và D cần phép đo riêng.

### Lời giải thực hành

```python
sample, _ = unpack(splits["validation"][:3])
inputs = tokenizer(sample, padding=True, return_tensors="pt").to(DEVICE)
with torch.inference_mode():
    model.eval()
    print(tuple(inputs["input_ids"].shape), tuple(model(**inputs).logits.shape))

val_x, val_y = unpack(splits["validation"])
preds = {
    "TF-IDF": baseline.predict(val_x),
    "Transformer": classify(model, tokenizer, val_x),
}
for name, pred in preds.items():
    wrong = [
        row[0] for row, y, p in zip(splits["validation"], val_y, pred)
        if y == 1 and p != y
    ]
    print(name, len(wrong), wrong)

predictors = {
    "TF-IDF": (lambda text: baseline.predict([text]), False),
    "Transformer": (
        lambda text: classify(model, tokenizer, [text]), DEVICE.type == "cuda"
    ),
}
for name, (predict_one, cuda) in predictors.items():
    print(name, [round(median_ms(predict_one, val_x, cuda), 3)
                 for _ in range(2)])
```

Bài 1 có ba hàng đầu vào và logits shape `(3, 3)`. Ở Bài 2, chọn một ID chỉ một mô hình đoán sai và một ID cả hai đều sai nếu có. Ở Bài 3, báo độ chênh giữa hai lần và giữ nguyên phần mềm, thiết bị, thứ tự câu khi lặp lại.
