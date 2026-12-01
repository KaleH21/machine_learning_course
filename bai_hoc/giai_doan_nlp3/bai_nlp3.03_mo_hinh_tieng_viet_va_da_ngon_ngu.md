# Bài NLP3.3 – Mô hình tiếng Việt và mô hình đa ngôn ngữ

Bài học kéo dài **2 buổi**. Buổi 1 xem cách hai hệ xử lý cùng câu. Buổi 2 so kết quả theo nhóm trên cùng dữ liệu.

## 🎯 Mục tiêu bài học

Sau bài này bạn có thể…

- Phân biệt tách từ tiếng Việt và mã hóa token con.
- Chuẩn bị đầu vào riêng cho PhoBERT và DistilBERT đa ngôn ngữ.
- Đối chiếu độ dài token, macro-F1 và lỗi nhóm trên cùng từng ID.
- Giải thích phép đối chứng cho thấy gì và cần kiểm soát thêm gì.

## 🔗 Ôn nhanh kiến thức cần có

- [NLP1.3](../giai_doan_nlp1/bai_nlp1.03_tach_cau_tach_tu.md) phân biệt âm tiết và từ.
- [NLP2.4](../giai_doan_nlp2/bai_nlp2.04_token_con_bpe_wordpiece_unigram.md) giới thiệu token con.
- [NLP3.2](bai_nlp3.02_fine_tuning_phan_loai_van_ban.md) cung cấp bộ split và vòng lặp tinh chỉnh.

## 🧩 Tìm lỗi trước khi chạy

Một notebook gửi chuỗi “Sinh viên hiểu bài” thẳng vào cả hai tokenizer. Cả hai đều trả ID nên nhóm kết luận đã chuẩn bị đúng. Hãy khoanh bước bị bỏ sót. Mô hình nào mong đợi một bước tách từ tiếng Việt trước khi tokenizer mã hóa thành ID?

## 💡 Trực giác

Hãy tưởng tượng hai người đọc cùng tờ giấy. Một người học cách đọc các cụm tiếng Việt đã đánh dấu ranh giới từ. Người kia quen với nguyên văn của nhiều ngôn ngữ. Cả hai có thể tiếp nhận cùng câu, nhưng dấu nối giữa các âm tiết có thể giúp người thứ nhất theo đúng cách đã học.

## 📖 Đối chiếu hai hệ thống

### 📌 Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ví dụ |
|---|---|---|
| Monolingual model | Mô hình đơn ngữ | PhoBERT tiền huấn luyện cho tiếng Việt. |
| Multilingual model | Mô hình đa ngôn ngữ | DistilBERT dùng một mô hình cho nhiều ngôn ngữ. |
| Word segmentation | Tách từ | Đánh dấu `sinh_viên` là một từ gồm hai âm tiết. |
| Subword tokenization | Mã hóa token con | Tokenizer vẫn có thể tách một từ đã phân đoạn thành nhiều ID. |
| Error slice | Nhóm phân tích lỗi | So kết quả riêng trên câu có từ “không” và câu có số. |

```text
Một văn bản gốc
├── tách từ tiếng Việt → tokenizer PhoBERT → classifier PhoBERT
└── giữ chuỗi gốc     → tokenizer DistilBERT → classifier DistilBERT
```

Thẻ PhoBERT khuyến nghị tách từ bằng RDRSegmenter của VnCoreNLP, cũng là công cụ dùng để chuẩn bị dữ liệu tiền huấn luyện. Bài dùng Underthesea để minh họa bước tách từ thuận tiện trên Colab. Công cụ này có thể tách khác RDRSegmenter, nhất là tên riêng và từ mới. Ghi rõ điều đó khi diễn giải kết quả. Phiên bản PhoBERT v2 ghi AGPL-3.0, còn DistilBERT đa ngôn ngữ ghi Apache 2.0. [Thẻ PhoBERT](https://huggingface.co/vinai/phobert-base-v2) · [Thẻ DistilBERT](https://huggingface.co/distilbert/distilbert-base-multilingual-cased) · [Tài liệu tách từ Underthesea](https://github.com/undertheseanlp/underthesea/blob/main/docs/versioned_docs/version-9.3.0/api/word-tokenize.md)

### Tính tay trước khi chấm

Nếu một câu dài 67 token trước cắt và giới hạn là 64, nó vượt ngân sách ba token. Một câu dài 21 token khi đi cùng câu đã cắt còn 64 vị trí sẽ nhận 43 token đệm. Nếu một nhóm có 5 câu, mô hình A đúng 3 và B đúng 4 thì accuracy lần lượt là 60% và 80%, chênh 20 điểm phần trăm. Hai nhóm có thể chứa chung một câu, nên cộng số đúng của các nhóm có thể đếm lặp.

So hai hệ thống trên cùng văn bản gốc, cùng split, giới hạn token, seed, số epoch và tiêu chí chọn epoch. Sự khác biệt có thể đến từ kiến trúc, số tham số, dữ liệu tiền huấn luyện, tokenizer và cách tách từ. Số token bằng nhau cũng có thể tương ứng với số ký tự khác nhau.

## 💻 Thực hành trên Colab

Chạy Ô 0–4 của [NLP3.2](bai_nlp3.02_fine_tuning_phan_loai_van_ban.md) trước. Bài dùng lại biến `model`, `tokenizer`, `splits` và các hàm từ bài đó. Cần khoảng nửa GB trọng số PhoBERT bổ sung. Dùng PyTorch từ 2.6 để nạp tệp trọng số `.bin` của phiên bản ghi trong bài. GPU giúp rút ngắn thời gian.

### Ô 1 – Cài bộ tách từ

```python
%pip install -q "underthesea==9.3.0"
```

### Ô 2 – So đầu vào của hai tokenizer

Sau Ô 1, nạp tokenizer PhoBERT và dùng một câu tự tạo. In dấu gạch dưới, dãy token con và số ID, gồm token đặc biệt.

```python
from functools import lru_cache
from underthesea import word_tokenize

PHO_ID = "vinai/phobert-base-v2"
PHO_REV = "86cd7fd4c148980922ac11a2cf5e257f2ba639e1"

@lru_cache(maxsize=1024)
def segmented(text):
    # Giữ cách tách nhất quán khi dùng lại câu trong nhiều epoch.
    return word_tokenize(text, format="text", use_token_normalize=False)

pho_tokenizer = AutoTokenizer.from_pretrained(PHO_ID, revision=PHO_REV)
example = "Sinh viên hài lòng với giảng viên."
for name, tok, text in [
    ("DistilBERT", tokenizer, example),
    ("PhoBERT", pho_tokenizer, segmented(example)),
]:
    print(name, text)
    print(tok.tokenize(text), len(tok(text)["input_ids"]))
```

Ở lần chạy mẫu, văn bản cho PhoBERT là “Sinh_viên hài_lòng với giảng_viên .”. Câu này tạo 7 ID với PhoBERT và 10 ID với DistilBERT, tính cả token đặc biệt. Số token phụ thuộc bộ từ vựng của từng kho đã ghim.

### Ô 3 – Tinh chỉnh PhoBERT

Sau Ô 2, dùng cùng hai epoch, lớp cuối mở khóa và validation như NLP3.2. Hàm `fit_encoder` khởi tạo đầu phân loại mới và trả bản tốt nhất.

```python
pho_model, pho_tokenizer = fit_encoder(PHO_ID, PHO_REV, segmented)
```

Kết quả mẫu trên CPU của PhoBERT là 0,529 và 0,738 macro-F1 validation ở hai epoch. Nếu bộ nhớ GPU hạn chế, chuyển `model` sang CPU bằng `model.to("cpu")` trong lúc huấn luyện PhoBERT, rồi gọi `model.to(DEVICE)` trước khi đối chiếu.

### Ô 4 – Chấm test, đếm số câu bị cắt và đọc lỗi

Sau Ô 3, dùng cùng 72 ID test. Chấm macro-F1 toàn tập. Với từng nhóm, in số câu, số đúng và tỷ lệ đúng. Các nhóm dùng quy tắc dễ kiểm tra. Nhóm “phủ định” ở đây là nhóm chứa một trong các từ khóa đã nêu.

```python
import re

def evaluate_encoder(name, encoder, tok, prepare, rows):
    texts, gold = unpack(rows)
    predictions = classify(encoder, tok, texts, prepare)
    lengths = [
        len(tok(prepare(text), truncation=False)["input_ids"])
        for text in texts
    ]
    cut = sum(length > LIMIT for length in lengths)
    print(name, "macro-F1:", round(macro_f1(gold, predictions), 3))
    print("Token min/max:", min(lengths), max(lengths), "| Số câu cắt:", cut)
    return predictions, lengths

def slice_report(texts, gold, a, b, groups):
    for name, rule in groups.items():
        indices = [i for i, text in enumerate(texts) if rule(text)]
        if not indices:
            print(name, "n=0")
            continue
        hits_a = sum(gold[i] == a[i] for i in indices)
        hits_b = sum(gold[i] == b[i] for i in indices)
        n = len(indices)
        print(name, "n=", n, "DistilBERT/PhoBERT:", hits_a, hits_b)
        print("Accuracy:", round(hits_a / n, 3), round(hits_b / n, 3))

test_rows = splits["test"]
test_x, test_y = unpack(test_rows)
distil_pred, distil_len = evaluate_encoder(
    "DistilBERT", model, tokenizer, raw_text, test_rows,
)
pho_pred, pho_len = evaluate_encoder(
    "PhoBERT", pho_model, pho_tokenizer, segmented, test_rows,
)
groups = {
    "phủ định": lambda t: bool(re.search(r"\b(không|chưa|chẳng)\b", t.lower())),
    "có số": lambda t: any(char.isdigit() for char in t),
    "ít nhất 20 đơn vị cách trắng": lambda t: len(t.split()) >= 20,
}
slice_report(test_x, test_y, distil_pred, pho_pred, groups)
```

Kết quả mẫu trên CPU. Hai hệ đều giữ đủ 72 câu trong giới hạn 64 token.

```text
DistilBERT macro-F1: 0.706
Token min/max: 4 45 | Số câu cắt: 0
PhoBERT macro-F1: 0.717
Token min/max: 4 32 | Số câu cắt: 0
phủ định n= 11 DistilBERT/PhoBERT: 7 6
Accuracy: 0.636 0.545
```

PhoBERT đạt macro-F1 toàn tập cao hơn trong lần chạy này. Trong 11 câu có từ khóa phủ định, DistilBERT đúng nhiều hơn một câu. Đọc nguyên văn, token và nhãn thật ở các ca hai mô hình bất đồng trước khi giải thích. Bảng nhóm ghi `n=0` nếu không có mẫu.

## ⚠️ Lỗi thường gặp

| Dấu hiệu | Cách sửa |
|---|---|
| PhoBERT nhận văn bản thô và trả tensor hợp lệ | In đầu vào trước token hóa để phát hiện thiếu bước tách từ. |
| So độ dài sau cắt | Đếm ID với `truncation=False` để thấy văn bản vượt giới hạn. |
| Dùng test chọn tokenizer hoặc epoch | Chốt trên validation rồi đánh giá test. |
| Nhóm nhỏ thắng tuyệt đối | In số mẫu và số đúng, bổ sung dữ liệu trước khi khái quát. |

## 🌍 Ứng dụng thực tế

- **Giáo dục.** Chọn mô hình có ít lỗi hơn trên phản hồi dài và câu phủ định.
- **Hỗ trợ sản phẩm.** Kiểm tra tên tính năng tiếng Anh nằm trong câu tiếng Việt.
- **Phân tích báo chí.** Đọc lỗi tách địa danh và tên tổ chức nhiều âm tiết.

## 📝 Tóm tắt

- Bắt đầu từ cùng văn bản và cùng nhãn, rồi áp dụng cách chuẩn bị đúng cho từng checkpoint.
- Đo token trước cắt và điểm theo nhóm có số mẫu rõ ràng.
- Chênh điểm giữa hai hệ thống phản ánh tổng hợp các khác biệt.

```text
Cùng split → chuẩn bị riêng → dự đoán → điểm, số token, lỗi theo nhóm
```

## ✅ Trắc nghiệm

### Nhớ và hiểu

1. PhoBERT cần đầu vào kiểu gì?
   A. Bỏ dấu · B. Đã tách từ tiếng Việt · C. Dịch sang Anh · D. ID của DistilBERT

2. Ví dụ nào biểu diễn hai âm tiết trong một từ cho PhoBERT?
   A. sinhviên · B. sinh,viên · C. sinh_viên · D. sinh/viên

3. Biến nào giữ nguyên khi đối chiếu hai checkpoint?
   A. Từng ID và nhãn của split · B. Tokenizer · C. Số lớp encoder · D. Chuỗi sau tách từ

4. Đếm độ dài trước cắt dùng giá trị gì?
   A. Số byte · B. Số âm tiết · C. Số ký tự · D. Số token ID gồm token đặc biệt

### Vận dụng

5. PhoBERT dài 67 token, DistilBERT dài 61 token, giới hạn 64. Mô hình nào cắt?
   A. DistilBERT · B. PhoBERT · C. Cả hai · D. Không mô hình nào

6. Nhóm có 5 câu, hai hệ đúng 3 và 4 câu. Chênh accuracy trong nhóm là bao nhiêu?
   A. 20 điểm phần trăm · B. 1 điểm phần trăm · C. 5 điểm phần trăm · D. 40 điểm phần trăm

7. Muốn đo chi phí tách từ ở mỗi lượt, đặt phép tách ở đâu?
   A. Trước đồng hồ và cache · B. Trong tập train · C. Bên trong phạm vi đo · D. Sau khi dừng đồng hồ

8. Có 0 câu không dấu. Bảng lỗi nên ghi gì?
   A. 100% đúng · B. 0% đúng · C. Điểm từ nhóm có dấu · D. Support 0 và điểm trống

### Phân tích

9. PhoBERT điểm cao hơn trên tập con. Có thể quy toàn bộ chênh lệch cho tách từ không?
   A. Có vì dùng cùng test · B. Chưa thể, nhiều yếu tố đổi cùng lúc · C. Có vì hai tokenizer đều dùng BPE · D. Có nếu chạy GPU

10. Muốn đo riêng ảnh hưởng của bỏ tách từ khi suy luận, chọn thiết kế nào?
   A. Đổi sang DistilBERT · B. Dùng hai tập khác nhau · C. Giữ checkpoint PhoBERT và cùng câu, đổi bước chuẩn bị · D. Tăng batch và đổi nhãn

## 🛠️ Thực hành

### Bài 1 – Đếm token

Sau Ô 2, lấy hai câu có “sinh viên” và “điểm danh”. Bước một in chuỗi tách từ. Bước hai đếm ID bằng hai tokenizer. Bước ba so chênh lệch.

```python
examples = ["Sinh viên đi học.", "Lớp điểm danh lúc 8 giờ."]
# TODO: In chuẩn bị đầu vào và số token ở cả hai hệ.
```

### Bài 2 – Đọc lỗi thật

Trên validation UIT-VSFC, tìm ba dòng hai hệ dự đoán khác nhau nếu có. Gợi ý. Lấy ID từ `splits`, giữ cùng thứ tự và in nhãn thật.

```python
rows = splits["validation"]
# TODO: Chạy hai hệ và liệt kê tối đa ba bất đồng.
```

### Bài 3 – Thử ảnh hưởng của tách từ

Thiết kế đối chiếu hai cách đưa cùng câu vào checkpoint PhoBERT đã tinh chỉnh. Nộp ID, số dự đoán đổi và một trường hợp giải thích được. Giữ cố định mô hình và tập validation.

```python
conditions = {}
# TODO: Chạy các điều kiện đã chọn và báo số nhãn đổi.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| PhoBERT mong văn bản dạng gì? | Đã tách từ tiếng Việt. |
| Dấu gạch dưới biểu thị gì? | Các âm tiết cùng từ ở đầu vào tách từ. |
| Phải dùng cùng tokenizer cho hai mô hình không? | Mỗi mô hình dùng tokenizer của nó. |
| Support là gì? | Số mẫu trong lớp hoặc nhóm. |
| Khi nào đếm token? | Trước khi cắt. |

## 🚀 Sang bài tiếp theo

[NLP3.4](bai_nlp3.04_nhan_dien_thuc_the_va_gan_nhan_chuoi.md) gán nhãn cho từng đơn vị trong câu. Nếu một từ bị tách thành ba token, nhãn ban đầu nên căn vào đâu?

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** PhoBERT học văn bản đã tách từ. A mất dấu, C đổi ngôn ngữ và D đổi bộ từ vựng.
2. **C.** Dấu gạch dưới nối âm tiết. A xóa biên, B và D chèn ký hiệu khác.
3. **A.** A giữ cùng mẫu gốc. B, C và D phụ thuộc hệ thống.
4. **D.** Giới hạn đặt trên dãy ID. Ba cách kia dùng đơn vị khác.
5. **B.** 67 vượt 64, 61 nằm trong giới hạn. A đảo kết quả, C và D gộp sai.
6. **A.** 4/5 trừ 3/5 bằng 0,2. B nhầm số câu với phần trăm, C và D dùng sai mẫu số.
7. **C.** C tính cả chi phí cần báo. A và D loại chi phí, B thuộc huấn luyện.
8. **D.** Không có mẫu nên tỷ lệ chưa xác định. A, B, C tạo điểm thiếu căn cứ.
9. **B.** Kiến trúc, dữ liệu tiền huấn luyện và tokenizer cùng thay đổi. A, C, D chưa cô lập tách từ.
10. **C.** C chỉ đổi tiền xử lý đầu vào và đo lệch khỏi thiết lập đã huấn luyện. A, B và D đổi thêm biến.

### Lời giải thực hành

```python
for text in ["Sinh viên đi học.", "Lớp điểm danh lúc 8 giờ."]:
    pho_text = segmented(text)
    print(pho_text, len(tokenizer(text)["input_ids"]),
          len(pho_tokenizer(pho_text)["input_ids"]))

rows = splits["validation"]
texts, gold = unpack(rows)
a = classify(model, tokenizer, texts)
b = classify(pho_model, pho_tokenizer, texts, segmented)
indices = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
for i in indices[:3]:
    print(rows[i][0], LABELS[gold[i]], LABELS[a[i]], LABELS[b[i]], texts[i])

raw_pho = classify(pho_model, pho_tokenizer, texts, raw_text)
changes = [i for i, (x, y) in enumerate(zip(b, raw_pho)) if x != y]
print("Số nhãn đổi:", len(changes))
if changes:
    i = changes[0]
    print(rows[i][0], texts[i], segmented(texts[i]))
```

Bài 1 dùng số ID thay cho số từ. Bài 2 ghi “không có bất đồng” nếu danh sách rỗng. Bài 3 đo tác động khi đổi đầu vào ở thời điểm suy luận. Muốn đo hiệu ứng của cả quy trình huấn luyện, cần tinh chỉnh lại dưới từng cách chuẩn bị.
