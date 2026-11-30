# Bài CV6.8 – Project CV-6 · Tìm ảnh bằng mô tả

> **CV6 · 3 buổi** · Buổi 1 chốt ảnh, từ khóa và tập truy vấn. Buổi 2 chạy hai cách xếp hạng. Buổi 3 chấm Recall@K và phân tích ca khó.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Tạo kho ảnh và bộ truy vấn có nhãn liên quan, gồm câu nhiều đáp án.
- Dùng cùng dữ liệu để so giao từ khóa với embedding CLIP.
- Tính Recall@K, phân biệt với Hit@K và đọc lỗi theo nhóm.
- Xuất bảng từng truy vấn và giải thích giới hạn của kết quả.

## Ôn nhanh kiến thức cần có

CV6.3 có CLIP, cosine và prompt. CV6.4 tách lỗi định vị và suy diễn. CV6.7 giữ giao thức đánh giá độc lập. Ôn truy xuất và recall ở CV3.2.

## Mở đầu

Thư viện ảnh nhận cả truy vấn ngắn “apple” lẫn câu “a fruit with a stem against a green background”. Một số ảnh có nhiều loại quả. Bạn phải chứng minh hệ thống tìm được các ảnh phù hợp và giải thích vì sao cách từ khóa hoặc embedding thắng ở từng nhóm.

## Trực giác

Tìm theo từ khóa giống tra mục lục. Khi tên gọi khớp, kết quả mạnh và dễ giải thích. Tìm theo embedding giống hỏi người hiểu nội dung ảnh. Cách thứ hai có thể hiểu câu diễn đạt khác, song vẫn dễ bỏ qua ràng buộc như số lượng hoặc vị trí.

## Phần 1 – Chốt dữ liệu và đầu ra

Nộp notebook chạy từ đầu, manifest ảnh và nguồn, truy vấn có nhãn kèm nhóm, bảng tổng hợp theo phương pháp, CSV từng truy vấn và ít nhất ba phân tích lỗi. Bài mẫu dùng 8 ảnh mẫu OpenCV. Metadata ngắn bằng tiếng Anh do bài viết trước khi chấm. Mỗi câu truy vấn có tập ID ảnh liên quan dựa trên nội dung thấy được. Ba truy vấn dev dùng kiểm tra cách tính và hình thức đầu ra. 12 truy vấn test giữ lại theo thiết kế, chia đều ba nhóm: từ khóa trực tiếp, diễn đạt lại và thuộc tính. Cả hai phương pháp xếp cùng 8 ảnh. Các nhóm dùng chung kho, vì thế kết quả đo chất lượng trên bộ truy vấn nhỏ, cần bộ ảnh khác để đo khả năng tổng quát. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Gallery | Kho ảnh | Tập ứng viên trả về cho từng truy vấn. | Tám ảnh có ID cố định. |
| Relevance set | Tập ảnh liên quan | Các ảnh thỏa truy vấn theo quy tắc đã chốt. | Ba ảnh phù hợp “fruit in close-up”. |
| Lexical baseline | Đường cơ sở từ khóa | So từ trong truy vấn với metadata ảnh. | Chấm Jaccard giữa hai tập từ. |
| Recall@K | Tỷ phần ảnh liên quan tìm được trong top K | Số ảnh đúng trong K kết quả chia số ảnh đúng của câu. | Top 3 tìm 2 trong 3 ảnh đúng, recall = 2/3. |
| Hit@K | Có ít nhất một ảnh đúng trong top K | Chỉ nhận 0 hoặc 1 cho mỗi câu. | Hai ảnh đúng trong top 3 vẫn cho Hit@3=1. |

## Phần 2 – Chốt quy tắc chấm

Đường cơ sở bỏ một tập từ chức năng đã chốt, chuyển chữ về thường và tính Jaccard. Với Q là tập từ truy vấn và M là từ metadata, $J=|Q\cap M|/|Q\cup M|$. Ví dụ Q={red, apple}, M={apple, fruit} có J=1/3. Các điểm không đơn vị. Nhánh CLIP mã hóa ảnh và mô tả bằng ViT-B/32 rồi xếp theo cosine. Hai nhánh dùng tên tệp để phá đồng điểm. Không đổi metadata, checkpoint hay câu truy vấn sau khi xem test. Nếu mở rộng, có thể thêm BM25 và từ đồng nghĩa rồi chốt trước trên dev.

Với mỗi câu q, $R@K(q)=|\operatorname{TopK}(q)\cap G_q|/|G_q|$, $G_q$ là tập ảnh đúng. Ví dụ G={A,B,C}, thứ hạng đầu [A,D,B] cho R@1=1/3, R@3=2/3, Hit@1=1. Lấy trung bình theo câu để mỗi truy vấn có trọng số bằng nhau. Khi câu chỉ có một ảnh đúng, Recall@K và Hit@K trùng. Bài chỉ chấm câu có ít nhất một ảnh đúng. Truy vấn không có đáp án cần phép đo từ chối riêng. [CLIP](https://arxiv.org/abs/2103.00020)

## Phần 3 – Thực hành Colab

### Bước 1 – Tạo manifest và bộ truy vấn

Chạy độc lập. Metadata có từ khóa ngắn. ID ảnh là tên tệp cố định. Các nhãn liên quan được gán từ ảnh và không dùng để tạo điểm.

```python
meta = {
    "apple.jpg": "apple red fruit closeup",
    "orange.jpg": "orange fruit citrus",
    "fruits.jpg": "fruit orange kiwi lemon banana slices",
    "baboon.jpg": "baboon monkey animal portrait",
    "butterfly.jpg": "butterfly insect nature wings",
    "building.jpg": "building exterior architecture office",
    "basketball1.png": "basketball ball people indoors",
    "cards.png": "playing cards red diamonds",
}
fruit = {"apple.jpg", "orange.jpg", "fruits.jpg"}
dev = [
    ("D1", "dev", "orange fruit", {"orange.jpg", "fruits.jpg"}),
    ("D2", "dev", "building", {"building.jpg"}),
    ("D3", "dev", "a butterfly", {"butterfly.jpg"}),
]
test = [
    ("T01", "tu_khoa", "apple", {"apple.jpg"}),
    ("T02", "tu_khoa", "basketball", {"basketball1.png"}),
    ("T03", "tu_khoa", "baboon", {"baboon.jpg"}),
    ("T04", "tu_khoa", "playing cards", {"cards.png"}),
    ("T05", "dien_dat", "a primate face seen up close", {"baboon.jpg"}),
    ("T06", "dien_dat", "a colorful insect with patterned wings",
     {"butterfly.jpg"}),
    ("T07", "dien_dat", "a facade with many repeated square forms",
     {"building.jpg"}),
    ("T08", "dien_dat", "people passing a ball indoors", {"basketball1.png"}),
    ("T09", "thuoc_tinh", "one whole round citrus fruit", {"orange.jpg"}),
    ("T10", "thuoc_tinh", "cut citrus next to green kiwi", {"fruits.jpg"}),
    ("T11", "thuoc_tinh", "fruit in close-up", fruit),
    ("T12", "thuoc_tinh", "a fruit with a stem against a green background",
     {"apple.jpg"}),
]
assert all(gold and gold <= meta.keys() for _, _, _, gold in dev + test)
print(len(meta), len(dev), len(test))
```

```text
8 3 12
```

### Bước 2 – Xếp từ khóa và kiểm tra metric

Sau bước 1. Dùng Python chuẩn. Tạo cùng dạng thứ hạng cho cả hai nhánh. Điểm bằng nhau phá bằng ID.

```python
import re

stop = set("a an the in of with on against next to and".split())


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - stop


def lexical(query):
    query_words = terms(query)
    scores = {}
    for name, description in meta.items():
        words = terms(description)
        union = query_words | words
        scores[name] = len(words & query_words) / len(union) if union else 0.0
    return sorted(scores, key=lambda name: (-scores[name], name))


def recall_at(ranking, relevant, k):
    return len(set(ranking[:k]) & relevant) / len(relevant)


def hit_at(ranking, relevant, k):
    return int(bool(set(ranking[:k]) & relevant))


assert recall_at(["A", "D", "B"], {"A", "B", "C"}, 3) == 2 / 3
for uid, _, query, gold in dev:
    ranked = lexical(query)
    print(uid, ranked[:3], round(recall_at(ranked, gold, 3), 3))
```

### Bước 3 – Cài CLIP cho Colab

Chạy ô riêng. Runtime cần PyTorch và TorchVision, GPU là tùy chọn. Lần đầu pipeline tải checkpoint ViT-B/32.

```python
%pip install -q git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
```

### Bước 4 – Mã hóa kho và truy vấn

Chạy sau bước 1 và 3. Mỗi ảnh mã hóa một lần. Kết quả score có một hàng cho từng truy vấn và một cột cho từng ảnh.

```python
from io import BytesIO
from urllib.request import urlopen

import clip
import torch
from PIL import Image
from torch.nn import functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()
base = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
names = sorted(meta)


def fetch_image(name):
    with urlopen(base + name, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


inputs = torch.stack([preprocess(fetch_image(name)) for name in names])
queries = dev + test
with torch.inference_mode():
    image_z = F.normalize(model.encode_image(inputs.to(device)).float())
    tokens = clip.tokenize([row[2] for row in queries]).to(device)
    text_z = F.normalize(model.encode_text(tokens).float())
    scores = (text_z @ image_z.T).cpu()

clip_results = {}
for row, values in zip(queries, scores, strict=True):
    indices = sorted(range(len(names)),
                     key=lambda idx: (-float(values[idx]), names[idx]))
    clip_results[row[0]] = [names[idx] for idx in indices]
print(tuple(scores.shape))
```

```text
(15, 8)
```

### Bước 5 – Báo Recall@K, xem ca khó và lưu CSV

Sau các bước 1–4. CSV chỉ chứa test. In trung bình chung và theo nhóm. Với mỗi hàng khó, kiểm tra ảnh nào đứng trước ảnh đúng.

```python
import csv
from statistics import mean

rows = []
for uid, group, query, gold in test:
    for method, result in (("tu_khoa", lexical(query)),
                           ("clip", clip_results[uid])):
        rows.append(dict(
            id=uid, group=group, query=query, method=method,
            relevant=" ".join(sorted(gold)), top3=" ".join(result[:3]),
            r1=recall_at(result, gold, 1), r3=recall_at(result, gold, 3),
            hit1=hit_at(result, gold, 1),
        ))

for method in ("tu_khoa", "clip"):
    for group in ("all", "tu_khoa", "dien_dat", "thuoc_tinh"):
        subset = [r for r in rows if r["method"] == method
                  and (group == "all" or r["group"] == group)]
        metrics = [round(mean(r[key] for r in subset), 3)
                   for key in ("r1", "r3", "hit1")]
        print(method, group, len(subset), metrics)

hard = [row for row in rows if row["r1"] < 1]
for item in sorted(hard, key=lambda row: (row["r3"], row["r1"], row["id"]))[:3]:
    print(item["id"], item["method"], item["relevant"], item["top3"])

with open("ket_qua_cv6.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
```

## Phần 4 – Đọc kết quả thử nghiệm

Kết quả mẫu CPU với CLIP ViT-B/32. Điểm trong bảng là trung bình theo câu.

| Nhóm | Số câu | Từ khóa R@1 | CLIP R@1 | Từ khóa R@3 | CLIP R@3 |
|---|---|---|---|---|---|
| Chung | 12 | 0,611 | 0,694 | 0,917 | 0,917 |
| Từ khóa trực tiếp | 4 | 1,000 | 0,750 | 1,000 | 0,750 |
| Diễn đạt lại | 4 | 0,500 | 0,750 | 0,750 | 1,000 |
| Thuộc tính | 4 | 0,333 | 0,583 | 1,000 | 1,000 |

- **T02, “basketball”.** Từ khóa tìm đúng ngay. CLIP xếp ảnh đúng ngoài top 3. Quả bóng chiếm vùng nhỏ trong ảnh xám và có nhòe, nên đáng kiểm tra bằng crop có kiểm soát ở một tập truy vấn mới.
- **T07, “a facade with many repeated square forms”.** Từ khóa không gặp từ chung với metadata của ảnh tòa nhà. CLIP lấy building.jpg ở hạng 1.
- **T11, “fruit in close-up”.** Cả hai tìm đủ ba ảnh đúng trong top 3. Mỗi nhánh chỉ tìm được một trong ba ở hạng 1, do đó Hit@1 là 1 và Recall@1 là 1/3.
- **T12, “a fruit with a stem against a green background”.** Cả hai xếp orange.jpg trước apple.jpg. Với yêu cầu có cuống, người chấm đã gán apple.jpg làm ảnh đúng. Đây là ca để kiểm tra mức ưu tiên thuộc tính nhỏ.

## Lỗi thường gặp

- Dùng Hit@K nhưng ghi là Recall@K. Thử một câu có nhiều ảnh đúng để kiểm tra mẫu số.
- Cho embedding và từ khóa xếp hai kho khác nhau. Dùng đúng ID và tập ứng viên chung.
- Gắn nhãn đúng/sai sau khi xem kết quả hai phương pháp. Chốt bằng ảnh và nội dung truy vấn trước.

## Ứng dụng thực tế

- Tìm ảnh minh họa trong kho biên tập bằng mô tả.
- Dò ảnh sản phẩm theo tên trực tiếp hoặc theo đặc điểm thị giác.

## Tóm tắt

- Chốt ảnh, truy vấn, từ khóa và nhãn trước khi chạy.
- Xếp cùng kho bằng hai cách, chấm macro Recall@K.
- Truy lại từng câu khó và phân biệt lỗi xếp hạng với giới hạn nhãn.

```text
Ảnh + metadata → từ khóa hoặc embedding → cùng thứ hạng ID
Truy vấn + tập ảnh đúng → Recall@K và Hit@K → báo cáo nhóm
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Gallery là gì?

- A. Kho ảnh ứng viên
- B. Bộ nhãn train
- C. Một seed
- D. Tệp CSV cá nhân

**Câu 2.** Tập relevance chứa gì?

- A. Điểm cosine của mọi ảnh
- B. Các ảnh thỏa câu truy vấn
- C. Chỉ ảnh xếp đầu
- D. Các ảnh bị bỏ

**Câu 3.** Baseline của dự án dùng gì?

- A. Optical flow
- B. Logit diffusion
- C. Jaccard trên từ
- D. Tọa độ máy ảnh

**Câu 4.** Metric nào chỉ hỏi có ít nhất một ảnh đúng?

- A. IoU
- B. RMSE
- C. Recall khi nhiều nhãn
- D. Hit@K

### Vận dụng

**Câu 5.** Có 3 ảnh đúng, top 3 chứa 2 ảnh đúng. Recall@3?

- A. 2/3
- B. 1
- C. 1/3
- D. 2

**Câu 6.** Cùng ca trên Hit@3 bằng gì?

- A. 2/3
- B. 1
- C. 2
- D. 0

**Câu 7.** Q={red,apple}, M={apple,fruit}. Jaccard?

- A. 1/2
- B. 1/4
- C. 1/3
- D. 1

**Câu 8.** 15 truy vấn và 8 ảnh, shape score?

- A. [8,15]
- B. [15,15]
- C. [8,8]
- D. [15,8]

### Phân tích

**Câu 9.** Hit@1 bằng 1, Recall@1 dưới 1. Vì sao?

- A. Có nhiều ảnh đúng và tìm được một
- B. Chưa tìm ảnh nào
- C. Gallery rỗng
- D. K bằng 0

**Câu 10.** Thấy một câu CLIP sai, muốn sửa prompt rồi vẫn dùng cùng câu làm test độc lập. Cách đúng?

- A. Cứ đổi vì chỉ một câu
- B. Chuyển điều chỉnh sang dev hoặc có test mới
- C. Xóa câu sau khi thấy thất bại
- D. Đổi nhãn để khớp

## Bài tập thực hành

### Bài 1 – Cơ bản

Tự tính R@1, R@3 và Hit@1 với tập {A,B,C} và thứ hạng [A,D,B]. Kiểm tra bằng hàm bước 2.

```python
toy_rank = ["A", "D", "B"]
toy_gold = {"A", "B", "C"}
# TODO: gọi ba thước đo
```

### Bài 2 – Trung bình

Với tám ảnh thật của dự án, viết bản tiếng Việt cho bốn câu về thuộc tính và giữ nguyên ảnh đúng. Báo thay đổi vị trí của ảnh đúng theo mỗi cặp. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

```python
translations = []
# TODO: lưu ID câu gốc, bản dịch và tập ảnh đúng
```

### Bài 3 – Thử thách

Mở rộng thành kho ít nhất 30 ảnh có vật giống nhau, thêm câu khó do hai người độc lập gán nhãn. Tiêu chí gồm manifest có nguồn, dev/test cố định và bảng lỗi theo nhóm.

```python
hard_queries = []
# TODO: bổ sung ảnh, truy vấn và nhãn theo giao thức đã định
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Recall@K chia cho gì? | Số ảnh liên quan của câu. |
| Hit@K có thể nhận giá trị nào? | 0 hoặc 1 mỗi câu. |
| Tại sao thêm nhóm diễn đạt? | Đo khả năng tìm khi từ thay đổi. |
| Phá đồng điểm theo quy tắc nào? | ID đã chốt. |
| Lúc nào dùng test? | Sau khi chốt phương pháp và dữ liệu. |

## Đọc thêm và câu hỏi chuyển bài

Khi đưa hệ thống truy xuất vào sử dụng, cần theo dõi lỗi và độ trễ ở những nhóm nào? [Lộ trình CV7](../../lo_trinh.md#cv7).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Kho ảnh là tập được xếp hạng. B, C, D không mô tả chung.
2. **B**. Danh sách chuẩn theo nội dung. A, C, D phụ thuộc mô hình.
3. **C**. Jaccard dùng hai tập từ. Các mục kia thuộc bài khác.
4. **D**. Hit là cờ tồn tại. A và B khác đại lượng, C đo tỷ phần.
5. **A**. Chia số đúng tìm được cho số đúng tổng. B là hit, C là phần thiếu, D chưa chia.
6. **B**. Có ít nhất một ảnh đúng. A là recall, C là số đúng, D sai điều kiện.
7. **C**. Giao một, hợp ba. Các đáp án khác đếm sai mẫu số.
8. **D**. Mỗi hàng là query, mỗi cột là ảnh. A đảo, B và C trộn số lượng.
9. **A**. Top 1 tìm một phần tập đúng. B, C, D gây hit bằng 0.
10. **B**. B giữ tính độc lập. A, C, D dùng kết quả test để chỉnh thước đo.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Kết quả là 1/3, 2/3 và 1.

```python
assert (recall_at(toy_rank, toy_gold, 1), recall_at(toy_rank, toy_gold, 3),
        hit_at(toy_rank, toy_gold, 1)) == (1 / 3, 2 / 3, 1)
```

#### Bài 2 – Trung bình

Gán bản dịch trước khi chấm. Tính embedding trên gallery đã có và báo Recall riêng từng ngôn ngữ. Nếu chạy lexical tiếng Việt, phải sửa tokenizer cho Unicode và ghi rõ metadata tiếng Anh khiến đây là phép thử khác.

#### Bài 3 – Thử thách

Chọn một họ vật có thuộc tính gần nhau. Ghi mức đồng thuận trước khi hợp nhất nhãn. Báo cả Recall@K, Hit@K, số mẫu theo nhóm và các ca hai phương pháp thất bại.
