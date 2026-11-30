# Bài 3.12 – Tổng quan Attention/Transformer

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 1 buổi (2–3 giờ) · Hình thức mở đầu: *Đố vui trước khi học*

> 🧭 **Bài tổng quan.** Mục tiêu là hiểu **trực giác** của Attention, tính tay được một lần, và thấy bức tranh toàn cảnh của Transformer. Chi tiết sẽ học kỹ ở bài NLP3.1–NLP3.3 (nhánh NLP) và [CV6.1 (Vision Transformer)](../giai_doan_cv6/bai_cv6.01_vision_transformer.md).

## 🎯 Sau bài này bạn sẽ

- Giải thích **Attention** bằng lời: mỗi từ "nhìn" sang các từ khác và chọn chú ý vào đâu.
- Hiểu bộ ba **Query – Key – Value** qua ví von tra cứu thư viện.
- **Tính tay** scaled dot-product attention cho một câu 3 token, và kiểm tra bằng code.
- Mô tả cấu trúc một khối **Transformer**: Multi-Head Attention, Feed-Forward, Add & Norm, Positional Encoding.
- Phân biệt các họ mô hình **BERT**, **GPT**, **ViT**, và biết mình muốn chọn nhánh CV hay NLP.

---

## 1. Đố vui trước khi học 🤔

Đọc hai câu:

> **Câu A:** "Cho thêm **đường** vào cà phê."
>
> **Câu B:** "Con **đường** này rất đông xe."

Cùng một chữ "**đường**", nhưng câu A là đường ăn (vị ngọt), câu B là đường đi (giao thông).

**Câu hỏi:**
1. Bạn dựa vào **chữ nào** trong câu để biết nghĩa của "đường"?
2. Nếu mô hình biểu diễn mỗi từ bằng **một vector cố định** (chữ "đường" luôn là một dãy số như nhau, bất kể câu nào), nó có phân biệt được hai nghĩa không?

### Đáp án

1. Câu A: nhờ "**cà phê**" (và "cho thêm"). Câu B: nhờ "**con**", "**đông xe**". Bạn tự động **chú ý** vào những từ liên quan nhất, và **bỏ qua** những từ ít liên quan.
2. **Không.** Một vector cố định cho chữ "đường" không thể vừa mang nghĩa "ngọt" vừa mang nghĩa "giao thông". Biểu diễn của một từ phải **phụ thuộc ngữ cảnh**: nó cần được "pha trộn" thông tin từ những từ xung quanh **có liên quan**.

**Attention** làm đúng điều đó: với mỗi từ, nó tính xem nên **chú ý bao nhiêu** vào từng từ khác trong câu, rồi pha trộn thông tin theo đúng tỉ lệ đó.

---

## 2. Vì sao cần Attention?

Bài 3.11 kết thúc với hai giới hạn của RNN:
1. **Nút cổ chai:** cả câu bị nén vào **một** vector h cuối cùng.
2. **Tuần tự:** phải xử lý xong từ thứ 99 mới đến từ thứ 100, và vẫn hay quên những từ ở xa.

```text
  RNN:        x₁ → x₂ → x₃ → ... → x₁₀₀ → [h cuối]     thông tin của x₁ phải đi qua 99 bước
  Attention:  mỗi từ NHÌN THẲNG vào mọi từ khác        x₁₀₀ "nhìn" x₁ trực tiếp, chỉ 1 bước
```

Với Attention, khoảng cách giữa hai từ **không còn quan trọng**: từ cuối đoạn văn có thể lấy thông tin từ từ đầu đoạn ngay lập tức. Và mọi từ được xử lý **cùng lúc**, tận dụng tối đa GPU.

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| Token | Đơn vị văn bản | Một từ hoặc một phần của từ mà mô hình xử lý | "cà phê", "đường" |
| Attention | Cơ chế chú ý | Mỗi token tính trọng số chú ý tới các token khác rồi lấy trung bình có trọng số | "đường" chú ý 58% vào "cà phê" |
| Self-attention | Tự chú ý | Attention trong cùng một câu: các token chú ý lẫn nhau | Câu A tự chú ý trong chính nó |
| Query (Q) | Truy vấn | "Tôi đang tìm thông tin gì?" | "đường" hỏi: ngữ cảnh của tôi là gì? |
| Key (K) | Khóa | "Tôi có thông tin về chủ đề gì?" | "cà phê" đáp: tôi về đồ uống |
| Value (V) | Giá trị | "Nội dung tôi sẽ đưa cho bạn nếu được chọn" | Ý nghĩa "đồ uống/ẩm thực" |
| Transformer | Transformer | Kiến trúc mạng xây dựng chủ yếu từ self-attention, không dùng RNN | GPT, BERT |

---

## 3. Query – Key – Value: ví von tra cứu thư viện

Bạn vào thư viện tìm sách về **"cách pha cà phê"**.

| Trong thư viện | Trong Attention |
|---|---|
| Câu bạn hỏi thủ thư: "cách pha cà phê" | **Query**: cái token hiện tại đang tìm |
| **Nhãn trên gáy** mỗi cuốn sách: "Ẩm thực", "Giao thông", "Lịch sử"... | **Key**: mỗi token tự mô tả mình "về cái gì" |
| **Nội dung** bên trong mỗi cuốn | **Value**: thông tin thật sự được lấy ra |
| Mức độ khớp giữa câu hỏi và nhãn | **Điểm** = tích vô hướng Query · Key (bài 1.8) |
| Bạn đọc kỹ cuốn khớp nhất, lướt qua cuốn hơi khớp, bỏ qua cuốn không liên quan | **Trọng số** = softmax của điểm; kết quả = trung bình có trọng số của Value |

Khác với thư viện thật (chọn hẳn **một** cuốn), Attention lấy **một chút** từ mọi cuốn, theo tỉ lệ độ khớp. Đó là attention **mềm** (soft attention), nhờ vậy mọi thứ đều có đạo hàm và học được bằng backprop.

---

## 4. Scaled Dot-Product Attention

### 4.1. Công thức

```text
                              ⎛  Q · Kᵀ  ⎞
  Attention(Q, K, V) = softmax⎜ ──────── ⎟ · V
                              ⎝   √d     ⎠
```

| Ký hiệu | Ý nghĩa | Shape (n token) |
|---|---|---|
| Q | Ma trận query, mỗi hàng là query của một token | (n, d) |
| K | Ma trận key | (n, d) |
| V | Ma trận value | (n, d_v) |
| Q · Kᵀ | Điểm khớp giữa **mọi cặp** token: hàng i, cột j = token i chú ý token j bao nhiêu | (n, n) |
| √d | Chia cho căn bậc hai số chiều để điểm không quá lớn | |
| softmax (theo hàng) | Biến điểm thành trọng số, mỗi hàng cộng bằng 1 (bài 3.2) | (n, n) |
| · V | Mỗi token nhận trung bình có trọng số của các Value | (n, d_v) |

**Vì sao chia √d?** Khi d lớn (ví dụ 64), tích vô hướng của hai vector có thể rất lớn. Softmax của các số lớn trở nên **cực đoan** (gần như one-hot), và gradient gần bằng 0 (giống sigmoid bão hòa ở bài 3.5). Chia √d giữ các điểm ở mức vừa phải.

### 4.2. Tính tay: chữ "đường" trong câu A

Câu A rút gọn thành 3 token: **["cà phê", "thêm", "đường"]**. Để dễ tính, mỗi vector chỉ có **2 chiều** (d = 2). Trong mô hình thật, Q, K, V được **học**. Ở đây ta cho sẵn:

| Token | Key (về chủ đề gì) | Value (nội dung) |
|---|---|---|
| cà phê | [1; 0] ("ẩm thực") | [1; 0] |
| thêm | [0; 1] ("hành động") | [0; 0] |
| đường | [0,5; 0,5] (lưng chừng) | [0; 1] |

Query của "đường" = **[2; 0]**: "tôi đang tìm ngữ cảnh về **ẩm thực** hay không?".

Chiều 1 của Value mang nghĩa "ẩm thực", chiều 2 mang nghĩa "bản thân chữ đường" (chưa rõ nghĩa).

**Bước 1: điểm = Query · Key của từng token**

```text
  cà phê: [2; 0] · [1; 0]     = 2×1 + 0×0     = 2
  thêm:   [2; 0] · [0; 1]     = 2×0 + 0×1     = 0
  đường:  [2; 0] · [0,5; 0,5] = 2×0,5 + 0×0,5 = 1
```

**Bước 2: chia √d = √2 ≈ 1,414**

```text
  [2; 0; 1] / 1,414 = [1,414; 0; 0,707]
```

**Bước 3: softmax**

| Token | Điểm | e^điểm | Trọng số = e^điểm / 7,141 |
|---|---|---|---|
| cà phê | 1,414 | 4,113 | **0,576** |
| thêm | 0 | 1,000 | **0,140** |
| đường | 0,707 | 2,028 | **0,284** |
| Tổng | | 7,141 | 1,000 |

**Bước 4: trung bình có trọng số của Value**

```text
  đầu ra = 0,576 × [1; 0] + 0,140 × [0; 0] + 0,284 × [0; 1] = [0,576; 0,284]
```

**Đọc kết quả:**
- "đường" chú ý **57,6%** vào "cà phê", nhiều nhất, đúng như trực giác ở phần đố vui.
- Biểu diễn mới của "đường" là [0,576; 0,284]: nó đã **hấp thụ** nghĩa "ẩm thực" (chiều 1) từ "cà phê". Vector của "đường" giờ đã **phụ thuộc ngữ cảnh**.
- Trong câu B, các token xung quanh có Key về "giao thông", nên "đường" sẽ hấp thụ nghĩa đó thay vào.

### 4.3. Cả câu cùng lúc: dạng ma trận

Thật ra **mọi** token đều làm phép tính trên **cùng lúc**: mỗi token có query riêng. Giả sử query của "cà phê" là [1; 0], của "thêm" là [0; 1]:

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))   # trừ max để ổn định (bài 3.2)
    return e / e.sum(axis=-1, keepdims=True)

def attention(Q, K, V):
    d = Q.shape[-1]
    diem = Q @ K.T / np.sqrt(d)                      # (n, n): điểm của mọi cặp token
    trong_so = softmax(diem)                         # mỗi hàng cộng bằng 1
    return trong_so @ V, trong_so

token = ["cà phê", "thêm", "đường"]
Q = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
K = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
V = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])

dau_ra, trong_so = attention(Q, K, V)
np.set_printoptions(precision=3, suppress=True)
print(trong_so)
print(dau_ra)
```

**Kết quả mẫu:**

```text
[[0.456 0.225 0.32 ]
 [0.225 0.456 0.32 ]
 [0.576 0.14  0.284]]
[[0.456 0.32 ]
 [0.225 0.32 ]
 [0.576 0.284]]
```

- **Hàng 3** (token "đường") khớp với bảng tính tay: [0,576; 0,14; 0,284] và đầu ra [0,576; 0,284]. ✓
- Ma trận trọng số có shape **(3, 3)**: hàng i cho biết token i chú ý vào từng token khác bao nhiêu. Mỗi hàng cộng bằng 1.

**So với PyTorch** (từ bản 2.0 có sẵn hàm này):

```python
import torch
import torch.nn.functional as F

t = lambda a: torch.tensor(a, dtype=torch.float32).unsqueeze(0)   # thêm chiều batch
print(F.scaled_dot_product_attention(t(Q), t(K), t(V))[0])
```

**Kết quả mẫu:**

```text
tensor([[0.4555, 0.3199],
        [0.2246, 0.3199],
        [0.5760, 0.2840]])
```

Khớp với bản NumPy đến 3 chữ số thập phân. ✓ (Lệch ở chữ số thứ 4 là do PyTorch tính bằng float32, NumPy bằng float64.)

### 4.4. Vẽ bản đồ chú ý

```python
import matplotlib.pyplot as plt

plt.imshow(trong_so, cmap="Blues")
plt.xticks(range(3), token); plt.yticks(range(3), token)
plt.xlabel("Được chú ý (Key)"); plt.ylabel("Token đang hỏi (Query)")
for i in range(3):
    for j in range(3):
        plt.text(j, i, f"{trong_so[i, j]:.2f}", ha="center", va="center")
plt.colorbar(); plt.title("Trọng số attention"); plt.show()
```

**Bạn sẽ thấy:** ô (đường, cà phê) đậm nhất ở hàng cuối. Với mô hình thật đã huấn luyện, người ta vẽ những bản đồ như vậy để "nhìn" xem mô hình đang dựa vào từ nào khi hiểu một từ.

### 4.5. Q, K, V từ đâu ra?

Ở trên ta cho sẵn Q, K, V. Trong Transformer, mỗi token có **một vector biểu diễn** x (embedding), và Q, K, V được tạo bằng **ba lớp Linear** (bài 3.9) học được:

```text
  Q = X · W_Q        K = X · W_K        V = X · W_V
```

Cùng một token, nhưng ba "vai" khác nhau: khi **hỏi** (Q), khi **được tìm** (K), khi **cung cấp nội dung** (V). Mạng tự học W_Q, W_K, W_V bằng backprop.

---

## 5. Kiến trúc Transformer

### 5.1. Multi-Head Attention: nhiều "góc nhìn"

Một từ có thể cần chú ý theo **nhiều kiểu quan hệ** cùng lúc: quan hệ ngữ pháp (chủ ngữ của động từ là ai?), quan hệ nghĩa (từ nào cùng chủ đề?), quan hệ vị trí (từ ngay trước là gì?). **Multi-Head Attention** chạy **nhiều attention song song** (nhiều "đầu", mỗi đầu có W_Q, W_K, W_V riêng), rồi ghép kết quả lại.

```python
mha = torch.nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
x = torch.randn(4, 5, 8)                         # 4 câu, mỗi câu 5 token, mỗi token vector 8 chiều
dau_ra, trong_so = mha(x, x, x)                  # self-attention: Q, K, V đều từ x
print(dau_ra.shape, trong_so.shape)
```

**Kết quả mẫu:**

```text
torch.Size([4, 5, 8]) torch.Size([4, 5, 5])
```

Đầu ra **cùng shape** với đầu vào (mỗi token vẫn là vector 8 chiều, nhưng đã được "pha" ngữ cảnh). Trọng số có shape (4, 5, 5): với mỗi câu, một ma trận 5×5 như mục 4.3 (mặc định là trung bình của các đầu).

### 5.2. Một khối Transformer

```text
          Đầu vào (n token × d chiều)
                    │
         ┌──────────┤
         │          ▼
         │   Multi-Head Self-Attention      ← các token trao đổi thông tin với nhau
         │          │
         └────────► + (Add)                  ← kết nối tắt: cộng lại đầu vào (như ô nhớ LSTM, bài 3.11)
                    │
                LayerNorm                    ← chuẩn hóa (họ hàng của BatchNorm, bài 3.7)
         ┌──────────┤
         │          ▼
         │   Feed-Forward (MLP 2 lớp)        ← mỗi token tự "suy nghĩ" riêng (bài 3.2)
         │          │
         └────────► + (Add)
                    │
                LayerNorm
                    │
          Đầu ra (n token × d chiều)  ──► khối Transformer tiếp theo (xếp chồng 6, 12, 96... khối)
```

Bạn đã biết **mọi thành phần** trong khối này:

| Thành phần | Đã học ở |
|---|---|
| Attention dùng softmax, tích vô hướng | Bài 3.2, 1.8, và bài này |
| Feed-Forward = MLP với ReLU (hoặc biến thể GELU) | Bài 3.2 |
| Kết nối tắt (cộng đầu vào) giúp gradient đi qua nhiều lớp | Bài 3.4 (vanishing gradient), 3.11 (ô nhớ LSTM) |
| LayerNorm | Bài 3.7 (BatchNorm) |
| Dropout | Bài 3.7 |
| Huấn luyện bằng AdamW + warmup + cosine | Bài 3.5, 3.7 |

### 5.3. Positional Encoding: thứ tự từ đâu ra?

Attention coi câu như một **túi** token: đổi chỗ "chó cắn người" thành "người cắn chó", mỗi token vẫn chú ý vào đúng những token đó, kết quả y hệt. Mất thông tin thứ tự!

Cách chữa: **cộng thêm** vào vector của mỗi token một vector **mã hóa vị trí** (positional encoding): token ở vị trí 1 cộng vector P₁, vị trí 2 cộng P₂... Vector vị trí có thể là các hàm sin/cos với tần số khác nhau (bản gốc), hoặc là tham số học được. Chi tiết ở bài NLP3.2.

### 5.4. Cái giá phải trả

Ma trận attention có kích thước **n × n**. Câu 1.000 token cần 1 triệu ô; 100.000 token cần **10 tỷ** ô. Bộ nhớ và tính toán tăng theo **bình phương** độ dài. Đây là lý do mô hình ngôn ngữ có giới hạn "độ dài ngữ cảnh", và là chủ đề nghiên cứu rất sôi động.

---

## 6. Bản đồ các họ mô hình

Transformer gốc (bài báo "Attention Is All You Need", 2017) gồm hai nửa: **Encoder** (hiểu câu nguồn) và **Decoder** (sinh câu đích), dùng cho dịch máy. Các họ mô hình sau này lấy một nửa hoặc cả hai:

| Họ | Dùng phần | Cách chú ý | Giỏi việc | Ví dụ |
|---|---|---|---|---|
| **BERT** | Encoder | Mỗi token nhìn **cả hai phía** (trước và sau) | **Hiểu**: phân loại văn bản, nhận diện thực thể, hỏi đáp | BERT, PhoBERT (tiếng Việt, bài NLP3.7) |
| **GPT** | Decoder | Mỗi token chỉ nhìn **phía trước** (không nhìn "tương lai") | **Sinh**: viết tiếp, chatbot | GPT, Llama, Claude |
| **T5 / BART** | Encoder + Decoder | Kết hợp | Dịch, tóm tắt | T5 |
| **ViT** | Encoder | Ảnh cắt thành các ô vuông (patch), mỗi ô là một "token" | **Ảnh**: phân loại, phát hiện | ViT (bài CV6.1) |
| **CLIP** | Hai encoder (ảnh + chữ) | | Nối ảnh với văn bản | Tìm ảnh bằng câu mô tả (bài CV6.3) |

**Ý nghĩa với lộ trình của bạn:** dù chọn **CV** hay **NLP**, cuối cùng bạn đều gặp Transformer. Kiến thức của bài này là cầu nối chung.

```text
                          Transformer (2017)
                                 │
          ┌──────────────────────┼──────────────────────┐
     Encoder (BERT)       Decoder (GPT)           Encoder cho ảnh (ViT)
     hiểu văn bản         sinh văn bản            hiểu ảnh
     NLP3.3–3.7           NLP3.3, NLP4            CV6.1, CV6.3 (CLIP)
```

---

## 7. Chọn nhánh: CV hay NLP?

Bạn đã hoàn thành phần lý thuyết của Giai đoạn 3. Trước Project 2, hãy tự trả lời:

| Câu hỏi | Nghiêng về CV | Nghiêng về NLP |
|---|---|---|
| Bạn thích làm việc với... | Ảnh, video, camera | Văn bản, hội thoại, tài liệu |
| Sản phẩm bạn muốn xây | Nhận diện biển số, đếm người, kiểm tra lỗi sản phẩm | Chatbot, phân tích bình luận, hỏi đáp trên tài liệu |
| Bài nào trong giai đoạn này bạn thấy hứng thú nhất? | 3.10 (CNN) | 3.11, 3.12 (chuỗi, attention) |
| Phần cứng | Cần GPU khá mạnh cho huấn luyện | Nhiều việc dùng được API mô hình có sẵn |

Không có lựa chọn sai. Lộ trình cho phép học **cả hai**, và Phần C (Triển khai) là chung.

---

## 8. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Quên chia √d | Trọng số attention gần như one-hot, mô hình học chậm | Luôn chia √d (hàm có sẵn của PyTorch đã làm) |
| Softmax sai chiều | Các **cột** cộng bằng 1 thay vì các hàng | Softmax theo chiều cuối (`axis=-1`): mỗi token (hàng) phân bổ chú ý của nó |
| Quên positional encoding khi tự xây Transformer | Mô hình không phân biệt được "chó cắn người" và "người cắn chó" | Cộng vector vị trí vào embedding |
| Nghĩ trọng số attention là "lời giải thích" chính xác | Kết luận quá mức từ bản đồ chú ý | Bản đồ attention chỉ là **một gợi ý** về cách mô hình hoạt động, không phải bằng chứng đầy đủ |
| Đưa văn bản rất dài vào mô hình | Hết bộ nhớ GPU | Chi phí tăng theo n²; cắt ngắn, chia đoạn |

---

## 9. Ứng dụng trong thực tế

- **Trợ lý AI, chatbot:** ChatGPT, Claude, Gemini đều là Transformer dạng Decoder, sinh từng token một, mỗi token chú ý vào toàn bộ các token phía trước.
- **Tìm kiếm và dịch thuật:** Google Search dùng các mô hình họ BERT để hiểu câu truy vấn; Google Dịch dùng Transformer.
- **Thị giác máy tính:** Vision Transformer và các mô hình như SAM (phân vùng mọi vật thể, bài CV4.4) dùng attention trên các ô ảnh.
- **Khoa học:** AlphaFold dùng các cơ chế attention để dự đoán cấu trúc 3D của protein, một bước tiến lớn của sinh học.

---

## 10. Tóm tắt

1. Biểu diễn của một từ phải phụ thuộc ngữ cảnh; Attention pha trộn thông tin từ các từ liên quan.
2. Query (đang tìm gì), Key (tôi về cái gì), Value (nội dung đưa ra).
3. Attention(Q, K, V) = softmax(Q·Kᵀ/√d)·V; mỗi hàng trọng số cộng bằng 1.
4. Mọi token nhìn thẳng vào mọi token: không quên xa, tính song song được.
5. Multi-Head: nhiều attention song song, mỗi đầu một "góc nhìn".
6. Khối Transformer = Attention + Feed-Forward + kết nối tắt + LayerNorm; cần positional encoding để biết thứ tự.
7. BERT (hiểu), GPT (sinh), ViT (ảnh): cả CV và NLP đều dẫn tới Transformer.

```text
                         Attention / Transformer
                                    │
      ┌─────────────────────────────┼─────────────────────────────┐
   Attention                    Transformer                     Họ mô hình
   Q·Kᵀ/√d → softmax → ·V       Multi-Head + FFN                BERT: hiểu (NLP)
   Q hỏi, K mô tả, V nội dung   Add & LayerNorm                 GPT: sinh (NLP)
   mỗi hàng cộng = 1            Positional Encoding             ViT, CLIP: ảnh (CV)
   nhìn thẳng mọi token         chi phí n²
```

**Học kỹ ở:** Attention & Self-Attention (NLP3.1), Kiến trúc Transformer (NLP3.2), BERT vs GPT (NLP3.3), Vision Transformer (CV6.1).

---

## 11. Bài tập

1. **Tính tay** attention cho token "thêm" (hàng 2 ở mục 4.3), query = [0; 1]. Kiểm tra với kết quả code.
2. Trong ví dụ ở mục 4.2, nếu **không chia √d**, trọng số chú ý của "đường" là bao nhiêu? So sánh và nhận xét.
3. Một câu có 512 token. Ma trận attention của **một** đầu có bao nhiêu phần tử? Mô hình có 12 đầu và 12 khối, tổng cộng bao nhiêu phần tử trọng số attention phải tính cho câu đó?
4. Viết lại hàm `attention` ở mục 4.3 bằng PyTorch (dùng `torch.softmax`, `@`, `.transpose(-2, -1)`), cho đầu vào có chiều batch (batch, n, d). So với `F.scaled_dot_product_attention`.
5. **Thử thách:** chứng minh bằng code rằng self-attention **không phân biệt thứ tự**: lấy X ngẫu nhiên (5 token × 4 chiều), cho Q = K = V = X. Hoán đổi thứ tự token (ví dụ đảo ngược), tính lại attention. Đầu ra mới có quan hệ gì với đầu ra cũ? Sau đó cộng thêm một vector vị trí khác nhau cho mỗi vị trí và kiểm tra lại.

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. Điểm: [0;1]·[1;0] = 0; [0;1]·[0;1] = 1; [0;1]·[0,5;0,5] = 0,5. Chia √2: [0; 0,707; 0,354]. e^điểm: [1; 2,028; 1,424], tổng 4,452. Trọng số: **[0,225; 0,456; 0,320]**. Đầu ra: 0,225 × [1; 0] + 0,456 × [0; 0] + 0,320 × [0; 1] = **[0,225; 0,320]**. Khớp hàng 2 của code. ✓
2. Không chia: điểm [2; 0; 1], e^điểm = [7,389; 1; 2,718], tổng 11,107 → **[0,665; 0,090; 0,245]**. Trọng số "sắc" hơn: tập trung nhiều hơn vào "cà phê". Với d nhỏ (2) khác biệt chưa lớn. Với d = 512, điểm có thể lên hàng chục, softmax gần như one-hot, gradient gần 0. Đó là lý do phải chia √d.
3. Một đầu: 512 × 512 = **262.144** phần tử. Tổng: 262.144 × 12 đầu × 12 khối = **37.748.736** (khoảng 38 triệu), chỉ cho một câu.
4. Code:
```python
def attention_torch(Q, K, V):
    d = Q.shape[-1]
    diem = Q @ K.transpose(-2, -1) / d ** 0.5         # (batch, n, n)
    return torch.softmax(diem, dim=-1) @ V

Qb, Kb, Vb = torch.randn(2, 5, 4), torch.randn(2, 5, 4), torch.randn(2, 5, 4)
print(torch.allclose(attention_torch(Qb, Kb, Vb), F.scaled_dot_product_attention(Qb, Kb, Vb), atol=1e-6))  # True
```
5. Code:
```python
X = torch.randn(5, 4)
dao = torch.arange(4, -1, -1)                         # thứ tự đảo ngược: 4, 3, 2, 1, 0
O1 = attention_torch(X, X, X)
O2 = attention_torch(X[dao], X[dao], X[dao])
print(torch.allclose(O2, O1[dao], atol=1e-6))         # True: đầu ra chỉ bị đảo y như đầu vào

P = torch.randn(5, 4)                                 # vector vị trí (mỗi vị trí một vector)
O1p = attention_torch(X + P, X + P, X + P)
Xd = X[dao] + P                                       # token đã đảo, nhưng vị trí thì vẫn 0..4
O2p = attention_torch(Xd, Xd, Xd)
print(torch.allclose(O2p, O1p[dao], atol=1e-6))       # False: giờ thứ tự đã có ảnh hưởng
```
   Không có vector vị trí, đảo thứ tự token chỉ làm đầu ra **đảo theo** (mỗi token vẫn ra đúng kết quả cũ): attention "không biết" thứ tự. Thêm vector vị trí, cùng một token ở vị trí khác sẽ có biểu diễn khác, nên kết quả thay đổi. Đây là lý do Transformer cần positional encoding.

---

## 12. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Attention giải quyết vấn đề gì của RNN? | Nút cổ chai một vector và xử lý tuần tự; mỗi token nhìn thẳng mọi token khác. |
| Q, K, V là gì? | Query: đang tìm gì; Key: tôi về cái gì; Value: nội dung đưa ra. |
| Công thức scaled dot-product attention? | softmax(Q·Kᵀ / √d) · V. |
| Vì sao chia √d? | Tránh điểm quá lớn làm softmax cực đoan và gradient gần 0. |
| Mỗi hàng của ma trận trọng số attention cộng bằng bao nhiêu? | 1 (softmax theo hàng). |
| Multi-Head Attention để làm gì? | Chạy nhiều attention song song, mỗi đầu học một kiểu quan hệ khác nhau. |
| Một khối Transformer gồm những gì? | Multi-Head Attention, Feed-Forward, kết nối tắt (Add), LayerNorm. |
| Vì sao cần positional encoding? | Self-attention không phân biệt thứ tự token. |
| BERT và GPT khác nhau thế nào? | BERT: encoder, nhìn hai phía, giỏi hiểu. GPT: decoder, chỉ nhìn phía trước, giỏi sinh. |
| Chi phí attention tăng thế nào theo độ dài n? | Theo n² (ma trận n × n). |

**Bài tiếp theo:** 3.13 – Project 2: Phân loại chữ số viết tay MNIST.
