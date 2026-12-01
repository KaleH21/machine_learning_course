# Bài NLP3.8 – Project NLP-2 – Đối chứng Transformer tiếng Việt

Đồ án kéo dài **3 buổi**. Buổi 1 chốt tác vụ, dữ liệu và phép đo. Buổi 2 phát triển hai hệ trên train và validation. Buổi 3 chấm test, đọc lỗi và bàn giao notebook.

## 🎯 Mục tiêu bài học

Sau bài này bạn có thể…

- Chọn một tác vụ và xây mốc cơ sở đo được.
- Cố định dữ liệu, thước đo, phiên bản và seed trước khi chấm.
- So mốc và Transformer trên cùng từng ID test.
- Bàn giao notebook chạy lại được, bảng kết quả và phân tích lỗi theo nhóm.

## 🔗 Ôn nhanh kiến thức cần có

- [NLP3.2](bai_nlp3.02_fine_tuning_phan_loai_van_ban.md) dựng mốc và tinh chỉnh phân loại.
- [NLP3.4](bai_nlp3.04_nhan_dien_thuc_the_va_gan_nhan_chuoi.md) chấm F1 thực thể.
- [NLP3.6](bai_nlp3.06_hoi_dap_trich_xuat_va_doc_hieu.md) chấm EM/F1 và ca không có đáp án.
- [NLP3.7](bai_nlp3.07_dich_may_va_tom_tat.md) đo điểm sinh và đọc lỗi theo nguồn.

## 🧩 Hội đồng chỉ có 5 phút

Hội đồng hỏi “Bản Transformer tốt hơn bao nhiêu, trên những ví dụ nào và tôi chạy lại kiểu gì?”. Một con số đơn lẻ khó trả lời cả ba. Hãy chuẩn bị bảng so hai hệ, các ID có kết quả khác nhau và lệnh chạy từ đầu.

## 💡 Trực giác

Hai người làm cùng một bài thi. Bạn có thể so điểm khi đề, đáp án và cách chấm giống nhau. Bài thi thử dùng để học và sửa. Bài thi cuối được giữ riêng đến khi cả hai đã chốt cách làm. Sau khi chấm, đọc cả câu hai người cùng sai và câu chỉ một người làm đúng.

### 📌 Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ví dụ |
|---|---|---|
| Baseline | Mốc cơ sở | TF-IDF với Logistic Regression. |
| Holdout test | Tập kiểm tra giữ riêng | Các ID không dùng để fit, chọn epoch hoặc ngưỡng. |
| Split manifest | Bảng kê tập chia | Tệp ghi ID và vai trò train, validation hoặc test. |
| Paired comparison | Đối chiếu theo cặp | Hai hệ dự đoán cho cùng một ID. |
| Error slice | Nhóm phân tích lỗi | Câu có từ phủ định hoặc dư giới hạn token. |
| Reproducibility | Khả năng tái lập | Người khác chạy lại với dữ liệu, phiên bản và seed được ghi. |

## Phần 1 – Chốt bài toán và cách chấm

### Bước 1 – Chọn một hướng

Hướng mặc định là phân loại cảm xúc tiếng Việt. Các hướng khác cũng đạt yêu cầu nếu có ghi nguồn, một mốc rõ và tập test độc lập.

| Hướng | Mốc cơ sở | Điểm chính và nhóm lỗi |
|---|---|---|
| Phân loại cảm xúc | TF-IDF + Logistic Regression | Macro-F1. Nhóm phủ định, trung tính, câu dài. |
| NER | Từ điển dựng từ train, ưu tiên cụm dài | Micro-F1 theo span và loại. Nhóm địa danh và thực thể dài. |
| Hỏi đáp trích xuất | Câu ngữ cảnh trùng nhiều từ hỏi nhất | EM, token F1. Báo riêng câu không đáp án. |
| Tóm tắt | Câu đầu văn bản | ROUGE-L. Nhóm bỏ sót số, tên hoặc phủ định. |

Với hướng khác phân loại, dùng quy trình ở bài tương ứng, giữ dự đoán theo đúng ID, đổi hàm chấm và bảng lỗi theo tác vụ. Viết cụ thể cách xử lý ca hòa, ca rỗng, ca bị cắt và ngưỡng chấp nhận.

### Bước 2 – Chốt giao thức

Ghi nguồn, giấy phép, đơn vị mẫu, cách chia và kiểm tra trùng. Dùng cùng văn bản gốc và nhãn cho hai hệ. Fit chỉ trên train. Chọn siêu tham số và ngưỡng trên validation. Giữ test đến khi cấu hình được khóa. Nếu đã đọc lỗi test để sửa mô hình, chuẩn bị tập giữ riêng mới cho vòng đánh giá sau. Với dữ liệu tự thu thập, chia theo nguồn hoặc tài liệu nếu các mẫu cùng nhóm dễ trùng. Khi chọn checkpoint, xem dữ liệu phát triển đã công bố để phát hiện trùng tập kiểm tra.

Ví dụ tiêu chí đặt trước. Một hệ có thể được chọn khi macro-F1 validation cao hơn mốc và recall lớp trung tính giảm tối đa 0,05. Độ trễ cần có phép đo và ngưỡng riêng nếu dùng trong tình huống tương tác. Sử dụng tiêu chí phù hợp mục tiêu của bạn và ghi trước khi chạy test.

## Phần 2 – Dựng mốc và Transformer

### Bước 1 – Chuẩn bị notebook

Với hướng phân loại, chạy Ô 0–4 của [NLP3.2](bai_nlp3.02_fine_tuning_phan_loai_van_ban.md). Ô 1 dùng tập con UIT-VSFC đã ghim ở cấp tệp. Hai mô hình nhận cùng ba tập chia. Ô 4 trả checkpoint tốt nhất theo validation. Giữ lần chạy này để thực hiện các bước dưới đây. Nếu đã thử nhiều cấu hình dựa trên kết quả test trong các bài trước, chọn một tập kiểm tra độc lập cho đồ án chính thức.

### Bước 2 – Lưu giao thức tái lập

Sau NLP3.2 Ô 4, ghi bảng kê ID và phiên bản. Chữ ký SHA-256 giúp phát hiện dữ liệu bị đổi. Tệp đầu ra chỉ lưu ID, nhãn và thông tin cấu hình. Chạy trong Colab, tệp nằm ở thư mục làm việc hiện tại. Dùng tên thư mục riêng cho từng lần chạy cần lưu.

```python
import hashlib
import json
import platform
from pathlib import Path

import datasets
import sklearn
import transformers

artifact_dir = Path("nlp2_artifacts")
artifact_dir.mkdir(exist_ok=True)

manifest = {
    split: [row[0] for row in rows]
    for split, rows in splits.items()
}
ids = [row_id for values in manifest.values() for row_id in values]
assert len(ids) == len(set(ids))

serialized = json.dumps(splits, ensure_ascii=False, sort_keys=True)
fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
settings = {
    "dataset": DATA_ID, "dataset_revision": DATA_REV,
    "encoder": MODEL_ID, "encoder_revision": MODEL_REV,
    "seed": SEED, "max_tokens": LIMIT, "batch_size": BATCH_SIZE, "epochs": 2,
    "learning_rate": 5e-5,
    "baseline": {"analyzer": "char", "ngram_range": [3, 5], "max_iter": 500},
    "epoch_selection": "validation macro-F1",
    "primary_metric": "macro-F1",
    "device": str(DEVICE), "python": platform.python_version(),
    "torch": torch.__version__, "transformers": transformers.__version__,
    "datasets": datasets.__version__, "scikit_learn": sklearn.__version__,
    "split_sha256": fingerprint, "split_ids": manifest,
}
path = artifact_dir / "protocol.json"
path.write_text(json.dumps(settings, ensure_ascii=False, indent=2),
                encoding="utf-8")
print(path, len(fingerprint), {name: len(v) for name, v in manifest.items()})
```

Kết quả dự kiến có `protocol.json`, mã băm gồm 64 ký tự và số ID mỗi tập. Cùng dữ liệu theo cùng thứ tự sẽ cho cùng mã băm. Mã băm không chứng minh rằng tập chia hết rò rỉ. Cần lưu cả quy tắc chia và nguồn.

## Phần 3 – Chấm test và đọc lỗi

### Bước 1 – Đo trên cùng ID đã chốt

Sau khi lưu giao thức, chạy một lượt tạo bảng dự đoán. Trong bảng, `gold` là nhãn gốc. `baseline` và `transformer` là hai chỉ số nhãn dự đoán. Dùng `zip(..., strict=True)` để phát hiện số hàng không khớp. Nếu dự đoán nằm ở tệp riêng, đối chiếu tập ID và nối theo ID trước khi chấm.

```python
import csv

test_rows = splits["test"]
assert [row[0] for row in test_rows] == manifest["test"]
texts, gold = unpack(test_rows)
base_pred = baseline.predict(texts)
transformer_pred = classify(model, tokenizer, texts)
records = []
for row, y, a, b in zip(test_rows, gold, base_pred, transformer_pred,
                        strict=True):
    records.append({
        "id": row[0], "gold": y, "baseline": int(a), "transformer": b,
    })

with (artifact_dir / "predictions.csv").open(
    "w", encoding="utf-8", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

for name in ("baseline", "transformer"):
    pred = [row[name] for row in records]
    print(name, "macro-F1:", round(macro_f1(gold, pred), 3))
print("Số dự đoán theo cặp:", len(records))
```

Kết quả mẫu trên CPU của hướng phân loại.

```text
baseline macro-F1: 0.752
transformer macro-F1: 0.706
Số dự đoán theo cặp: 72
```

Nếu cần thời gian xử lý, dùng phép đo ở NLP3.2 Ô 5 trên cùng máy, cùng số câu và báo kích thước lô. Ghi độ trễ riêng khi CPU và GPU khác nhau.

### Bước 2 – Giải thích chênh lệch theo nhóm

Chọn tiêu chí nhóm trên validation trước. Dùng nguyên tắc đã chốt trên test. Mã dưới đây đếm câu đúng của mỗi bên và bốn trạng thái theo cặp. Một mẫu có thể thuộc nhiều nhóm, vì vậy không cộng nhóm để tính điểm toàn tập.

Ví dụ trên tám mẫu, cả hai cùng đúng ba, mốc đúng riêng một, Transformer đúng riêng hai và cả hai sai hai. Accuracy mốc là `(3+1)/8 = 0,50`, Transformer là `(3+2)/8 = 0,625`. Chênh lệch bằng 0,125 hay 12,5 điểm phần trăm. Đây là accuracy, còn macro-F1 cần tính F1 theo từng lớp rồi lấy trung bình.

```python
import re
from collections import Counter

def paired_counts(rows):
    return Counter(
        (row["baseline"] == row["gold"], row["transformer"] == row["gold"])
        for row in rows
    )

rules = {
    "toàn tập": lambda text, y: True,
    "phủ định": lambda text, y: bool(
        re.search(r"\b(không|chưa|chẳng)\b", text.casefold())
    ),
    "trung tính": lambda text, y: y == 1,
    "dài từ 20 đơn vị cách trắng": lambda text, y: len(text.split()) >= 20,
}
for group, rule in rules.items():
    chosen = [row for row, text in zip(records, texts, strict=True)
              if rule(text, row["gold"])]
    counts = paired_counts(chosen)
    print(group, "n=", len(chosen), "cả hai đúng", counts[True, True],
          "chỉ mốc", counts[True, False],
          "chỉ Transformer", counts[False, True],
          "cả hai sai", counts[False, False])
for row in records:
    if row["baseline"] != row["transformer"]:
        print("ID cần đọc:", row["id"])
```

Kết quả mẫu của nhóm trung tính có 24 câu. Hai hệ cùng đúng 10 câu. Chỉ mốc đúng 6 câu, chỉ Transformer đúng 4 câu và cả hai cùng sai 4 câu. Sau khi đọc ID, chọn ví dụ đại diện cho mốc tốt hơn, Transformer tốt hơn và cả hai sai nếu có. Báo cả quan sát bất lợi cho hệ bạn chọn.

## Phần 4 – Bàn giao và tự chấm

### Bước 1 – Nộp hồ sơ

- Notebook chạy từ đầu, phiên bản dữ liệu và mô hình, seed và cấu hình.
- Bảng kê tập chia, nguồn và điều kiện sử dụng dữ liệu.
- Bảng chỉ số theo cặp và ít nhất ba ví dụ lỗi có ID, nhóm, nhãn thật, dự đoán và giải thích.
- Kết luận có điều kiện áp dụng. Nêu mức chênh điểm, số mẫu, độ trễ nếu tác vụ cần và giới hạn của tập đánh giá.

### Bước 2 – Dùng rubric

| Tiêu chí | Điểm |
|---|---:|
| Đặc tả rõ và split giữ riêng, có kiểm tra trùng theo nguồn khi có thể | 25 |
| Hai hệ chạy được và đối chiếu cùng từng ID bằng thước đo đúng | 25 |
| Nhóm lỗi có support và ví dụ chứng minh điều giải thích | 25 |
| Notebook, phiên bản, giao thức và tệp đầu ra tái lập được | 25 |

## ⚠️ Lỗi thường gặp

| Dấu hiệu | Cách sửa |
|---|---|
| Hai tệp dự đoán có cùng số dòng nhưng khác thứ tự | Nối theo ID và kiểm tra đủ hai phía trước khi chấm. |
| Thử nhiều phiên bản trên test | Quay về validation để chọn, dùng tập test mới cho xác nhận. |
| Điểm cao nhưng ca phủ định lỗi nhiều | Báo nhóm riêng, số mẫu và đọc các câu sai tiêu biểu. |
| Người khác chạy ra split khác | Lưu phiên bản, quy tắc tạo split, seed, ID và mã băm. |

## 🌍 Ứng dụng thực tế

- **Giáo dục.** Chọn hệ gắn nhãn phản hồi dựa trên chất lượng lớp trung tính và độ trễ.
- **Tòa soạn.** So công cụ tóm tắt theo tỷ lệ giữ đúng số liệu rồi quyết định khâu duyệt.
- **Hỗ trợ khách hàng.** So hai bộ hỏi đáp và kiểm tra tỷ lệ trả lời thiếu căn cứ.

## 📝 Tóm tắt

- Chốt giao thức và tập giữ riêng trước khi chấm.
- So hai hệ trên cùng ID, đo bằng thước phù hợp tác vụ.
- Bàn giao kết quả có thể chạy lại và có ví dụ lỗi giải thích được.

```text
Đặc tả → dữ liệu cố định → mốc và Transformer → test theo cặp → báo cáo
```

## ✅ Trắc nghiệm

### Nhớ và hiểu

1. Vì sao cần mốc cơ sở?
   A. Để biết Transformer mang lại giá trị gì · B. Để bỏ tập test · C. Để chọn nhãn theo dự đoán · D. Để tăng token

2. Tệp liệt kê ID và vai trò train/dev/test gọi là gì?
   A. Token mask · B. Bảng kê tập chia · C. Logit · D. Trọng số

3. Chọn epoch ở đâu?
   A. Train dùng làm test · B. Tập test · C. Validation · D. Nguồn chưa gán nhãn bất kỳ

4. Báo tỷ lệ lỗi trong nhóm cần ghi thêm gì?
   A. Số lớp encoder · B. Tên thư mục · C. Mã màu · D. Số mẫu nhóm

### Vận dụng

5. Hai hệ đúng 8 và 9 trên cùng 10 mẫu. Chênh accuracy bao nhiêu?
   A. 10 điểm phần trăm · B. 1 điểm phần trăm · C. 20 điểm phần trăm · D. 90 điểm phần trăm

6. Một ID nằm ở train và test. Làm gì trước khi fit?
   A. Giữ nguyên · B. Loại trùng theo quy tắc đã chốt và ghi lại · C. Đổi nhãn test · D. Chỉ xáo train

7. Nhóm không dấu có hai câu, Transformer đúng cả hai. Báo thế nào?
   A. Mô hình giải quyết mọi câu không dấu · B. Xóa nhóm · C. Ghi 2/2 và nêu giới hạn số mẫu · D. Chỉ in 100%

8. Hai tệp dự đoán cùng số dòng nhưng ID khác. Bước tiếp theo?
   A. So theo thứ tự dòng · B. Điền ID thiếu bằng 0 · C. Lấy dòng mà mô hình đúng · D. Dừng và đối chiếu tập ID

### Phân tích

9. Điểm test giảm sau khi sửa tiền xử lý theo lỗi test. Diễn giải nào đúng?
   A. Cần tập giữ riêng mới để đánh giá độc lập · B. Test vẫn độc lập vì tên không đổi · C. Xóa kết quả cũ và tiếp tục chỉnh · D. Chỉ đổi seed

10. Transformer nhỉnh hơn nhưng chậm hơn, nhóm phủ định kém hơn. Quyết định nào có căn cứ?
   A. Luôn triển khai · B. Chọn theo tiêu chí đã chốt và báo đánh đổi · C. Chỉ nhìn macro-F1 · D. Loại nhóm phủ định

## 🛠️ Thực hành

### Bài 1 – Kiểm tra bảng kê

Sau Phần 2, mở lại bảng kê. In số ID từng tập, số ID duy nhất và kiểm tra mã băm 64 ký tự.

```python
manifest_file = artifact_dir / "protocol.json"
# TODO: Đọc JSON, kiểm tra số ID và độ dài mã băm.
```

### Bài 2 – Báo lỗi có điều kiện trên dữ liệu thật

Dùng bản ghi UIT-VSFC ở Phần 3. Tìm ca chỉ mốc đúng và ca chỉ Transformer đúng trong nhóm trung tính. Thêm một câu cả hai sai nếu có. Chỉ ghi ID và diễn giải ngắn trong bản bàn giao nếu điều kiện dữ liệu không cho phân phối nguyên câu. [Thẻ UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)

```python
neutral_rows = []  # TODO: Lọc nhãn thật 1.
# TODO: In các trạng thái theo cặp rồi chọn ID để đọc lỗi.
```

### Bài 3 – Phản biện kết luận

Viết quyết định một đoạn dựa trên bảng test. Kèm một phản ví dụ, điều kiện làm thay đổi quyết định và phép đo bổ sung. Đổi hướng sang NER, QA hoặc tóm tắt nếu muốn. Giữ thước đo chính phù hợp tác vụ đã chọn.

```python
decision = {}  # TODO: Điền quyết định, căn cứ và giới hạn.
# TODO: Xuất JSON để người đọc đối chiếu với kết quả.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Tập nào chọn epoch? | Validation. |
| Tập nào báo điểm cuối? | Test giữ riêng. |
| So hai bản dự đoán theo gì? | Theo ID mẫu. |
| Nhóm lỗi cần báo số gì? | Support, số đúng hoặc số lỗi. |
| Cần ghi gì để tái lập? | Phiên bản, ID, seed, cấu hình và môi trường. |

## 🚀 Sang chặng tiếp theo

[NLP4](../../lo_trinh.md#nlp4) thêm truy xuất và dẫn nguồn. Nếu câu hỏi không có câu trả lời trong tài liệu đã lấy, bạn sẽ tách lỗi truy xuất với lỗi đọc hiểu bằng cách nào?

## 🔒 Đáp án

### Trắc nghiệm

1. **A.** Mốc tạo căn cứ so sánh. B, C, D làm thay nhiệm vụ hoặc không liên quan.
2. **B.** Bảng kê giúp tái lập tập chia. A, C và D là thành phần tính toán.
3. **C.** Validation giữ riêng để chọn. A và B làm mất đánh giá độc lập, D thiếu thước đo.
4. **D.** Số mẫu xác định mẫu số. A, B, C không cho biết độ lớn nhóm.
5. **A.** 9/10 trừ 8/10 là 0,1. B nhầm đếm, C và D dùng số khác.
6. **B.** B xử lý rò rỉ. A, C và D giữ trùng hoặc làm hỏng nhãn.
7. **C.** C giữ ngữ cảnh của tỷ lệ. A suy rộng, B bỏ quan sát, D thiếu support.
8. **D.** D bảo vệ điều kiện cùng mẫu. A, B và C có thể so các câu khác nhau.
9. **A.** Test đã ảnh hưởng quyết định, cần tập mới. B, C, D không khôi phục độc lập.
10. **B.** B xét mục tiêu, điểm nhóm và thời gian. A, C, D bỏ thông tin quan trọng.

### Lời giải thực hành

```python
saved = json.loads((artifact_dir / "protocol.json").read_text("utf-8"))
all_ids = [row_id for values in saved["split_ids"].values() for row_id in values]
assert len(all_ids) == len(set(all_ids))
assert len(saved["split_sha256"]) == 64
print({name: len(values) for name, values in saved["split_ids"].items()})

neutral = [row for row in records if row["gold"] == 1]
print(dict(paired_counts(neutral)))
for baseright, modelright in [(True, False), (False, True), (False, False)]:
    cases = [
        row["id"] for row in neutral
        if (row["baseline"] == row["gold"],
            row["transformer"] == row["gold"]) == (baseright, modelright)
    ]
    print(baseright, modelright, cases[:1])

delta = macro_f1(gold, transformer_pred) - macro_f1(gold, base_pred)
decision = {
    "test_macro_f1_difference": round(delta, 4),
    "test_size": len(records),
    "scope": "Tập con UIT-VSFC cân bằng",
    "review": "Đọc nhóm trung tính và đo độ trễ trước khi chọn hệ.",
}
(artifact_dir / "decision.json").write_text(
    json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
)
```

Bài 1 cho 144, 48 và 72 ID. Bài 2 báo danh sách rỗng nếu thiếu một trạng thái. Ở Bài 3, nếu Transformer đạt điểm cao hơn nhưng chậm hơn và bỏ sót nhiều câu trung tính, lấy tiêu chí đã chốt để quyết định. Ví dụ, giữ mốc cho chế độ tương tác nếu ứng viên vượt ngân sách độ trễ. Đo lại trên một tập độc lập lớn hơn nếu muốn suy rộng kết luận.
