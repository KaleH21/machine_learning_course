# Bài NLP2.5 – Self-attention, vị trí và mặt nạ

> **NLP2 · 2 buổi.** Buổi 1 tính Q, K, V bằng tay. Buổi 2 kiểm chứng mặt nạ và tín hiệu vị trí bằng PyTorch.

## 🎯 Sau bài này bạn có thể

- Tạo Q, K, V từ một chuỗi và đọc shape từng phép nhân.
- Tính trọng số chú ý và vector đầu ra cho hai token.
- Phân biệt mặt nạ đệm và mặt nạ nhân quả.
- Giải thích cách thông tin vị trí giúp attention phân biệt thứ tự.

## 🔗 Ôn nhanh

Bài 1.6 ôn ma trận. Bài 3.12 giới thiệu attention. NLP2.3 nêu giới hạn trạng thái cố định và NLP2.4 tạo mask đệm.

## 🧩 Từ nào giúp hiểu “ổn”?

So “mạng ổn” và “mạng chưa ổn”. Khi cập nhật biểu diễn của “ổn”, ta cần một cách lấy thêm thông tin từ “chưa”. Khi sinh tiếp, mô hình phải làm điều đó bằng phần văn bản đã có.

## 💡 Trực giác

Mỗi vị trí có câu hỏi về thông tin nó cần, một nhãn mô tả nội dung nó giữ và phần nội dung gửi đi. Câu hỏi được so với các nhãn, rồi vị trí trộn nội dung theo độ phù hợp. Mặt nạ quy định mục nào được dùng.

## 📖 Tính điểm và trộn vector

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Self-attention | Tự chú ý | Q, K, V xuất phát từ cùng chuỗi. | “ổn” tham chiếu “chưa” trong câu. |
| Query (Q) | Truy vấn | Vector dùng để hỏi thông tin. | Hàng Q của “ổn”. |
| Key (K) | Khóa | Vector được so với truy vấn. | Hàng K của “chưa”. |
| Value (V) | Giá trị | Vector đi vào tổng có trọng số. | Nội dung mà “chưa” gửi đi. |
| Causal mask | Mặt nạ nhân quả | Chặn khóa nằm sau truy vấn trong chuỗi sinh. | Bước 0 chỉ thấy khóa 0. |
| Positional encoding | Mã hóa vị trí | Thêm thông tin thứ tự hoặc khoảng cách vào mô hình. | Cộng vector khác nhau ở vị trí 0 và 1. |

### Tính tay với hai vị trí

Với $X$ là ma trận đầu vào, $W_Q,W_K,W_V$ là các phép chiếu đã học trong mô hình, đặt $Q=XW_Q$, $K=XW_K$, $V=XW_V$. Các hàng ứng với token. Ở đây $X$ là ma trận đơn vị $2\times2$, $W_Q=W_K=X$, và $W_V$ có đường chéo 2, 4. Do đó $Q=K=X$, còn $V$ có hai hàng $(2,0)$, $(0,4)$.

$$
A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right),
\qquad Y=AV.
$$

$d_k=2$ là số chiều khóa, $M$ là ma trận mặt nạ cộng, bằng 0 ở nơi được nhìn và $-\infty$ ở nơi bị chặn. $A$ là trọng số không đơn vị, chuẩn hóa theo từng hàng truy vấn. $Y$ là đầu ra theo từng vị trí. Hàng 0 trước mask có điểm $(1/\sqrt{2},0)$ và softmax khoảng $(0{,}670,0{,}330)$. Khi chặn tương lai, hàng 0 còn $(1,0)$, cho $Y_0=(2,0)$. Hàng 1 được nhìn cả hai khóa, có trọng số khoảng $(0{,}330,0{,}670)$ và cho $Y_1\approx(0{,}660,2{,}679)$.

Mỗi head (đầu chú ý) có các phép chiếu riêng. Mô hình ghép đầu ra của nhiều head rồi chiếu tiếp. Riêng self-attention không kèm vị trí hay mặt nạ có tính đồng biến theo hoán vị: đổi trật tự đầu vào làm hàng đầu ra đổi theo cùng trật tự. Quan hệ có hướng như “chưa” đứng **trước** “ổn” cần tín hiệu thứ tự. Transformer gốc cộng vector sin/cos vào embedding. Mô hình khác có thể học vector vị trí hoặc đưa quan hệ vị trí tương đối vào attention. [Bài báo Transformer](https://arxiv.org/abs/1706.03762)

```text
Token thật:  a  b       Nhìn được: 1
Causal cho phép         Chặn:      0
Truy vấn a → 1  0
Truy vấn b → 1  1
```

Mask đệm bỏ các khóa đệm dù chúng đứng trước hay sau truy vấn. Với đầu ra ở vị trí pad, bỏ qua khi chấm loss hoặc gộp biểu diễn. Với cách viết softmax thủ công, mỗi truy vấn được tính phải có ít nhất một khóa hợp lệ.

## 💻 Thực hành trên Colab

### Ô 1 – Tính attention thủ công trên tensor

Chạy với PyTorch có sẵn. Dùng dữ liệu tự tạo và đúng ma trận tính tay ở trên.

```python
from math import sqrt

import torch
from torch.nn import functional as F

x = torch.eye(2)
w_q = w_k = torch.eye(2)
w_v = torch.diag(torch.tensor([2.0, 4.0]))
q, k, v = x @ w_q, x @ w_k, x @ w_v
scores = q @ k.T / sqrt(k.shape[-1])

# True trong allow nghĩa là được nhìn.
allow = torch.ones((2, 2), dtype=torch.bool).tril()
weights = scores.masked_fill(~allow, float("-inf")).softmax(dim=-1)
output = weights @ v
for matrix in (weights, output):
    print([[round(x, 3) for x in row] for row in matrix.tolist()])
```

```text
[[1.0, 0.0], [0.33, 0.67]]
[[2.0, 0.0], [0.66, 2.679]]
```

### Ô 2 – Đối chiếu với PyTorch và thử bỏ khóa đệm

Chạy sau Ô 1. Thêm trục batch và head thành `[1,1,2,2]`. Trong API `scaled_dot_product_attention`, bool `True` là được nhìn. Với `MultiheadAttention`, bool mask lại dùng `True` để chặn. [Tài liệu PyTorch về scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [Tài liệu MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)

```python
q_head, k_head, v_head = (t[None, None] for t in (q, k, v))
actual = F.scaled_dot_product_attention(
    q_head, k_head, v_head, attn_mask=allow, dropout_p=0.0
)
torch.testing.assert_close(actual[0, 0], output)

key_is_real = torch.tensor([True, False])
pad_output = F.scaled_dot_product_attention(
    q_head, k_head, v_head, attn_mask=key_is_real[None, :],
    dropout_p=0.0,
)
print("Khớp cách tính tay:", tuple(actual.shape))
print("Đầu ra ở truy vấn thật:", pad_output[0, 0, 0].tolist())
```

```text
Khớp cách tính tay: (1, 1, 2, 2)
Đầu ra ở truy vấn thật: [2.0, 0.0]
```

### Ô 3 – Phân biệt cùng embedding ở hai vị trí

Chạy sau Ô 1. Chỉ minh họa cặp sin/cos đầu của mã hóa Transformer với góc bằng vị trí tính theo radian. Cặp tần số khác có hệ số khác.

```python
position = torch.arange(2, dtype=torch.float32)
pos_vector = torch.stack([position.sin(), position.cos()], dim=-1)
same_token = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
encoded = same_token + pos_vector
for row in encoded:
    print([round(float(value), 3) for value in row])
```

```text
[1.0, 1.0]
[1.841, 0.54]
```

## ⚠️ Lỗi thường gặp

- **Softmax theo cột.** Tổng mỗi hàng khác 1. Chuẩn hóa chiều khóa, thường là `dim=-1`.
- **Đảo quy ước bool.** Trọng số tương lai khác 0. Kiểm tra tài liệu API và thử một hàng có đúng một khóa.
- **Dùng mask đệm làm mask nhân quả.** Token thật vẫn nhìn được tương lai. Dựng hai điều kiện rồi kết hợp đúng quy ước.
- **Coi trọng số là lời giải thích đầy đủ.** Kết quả phụ thuộc V, nhiều head và các tầng sau. Dùng phép thử thay đổi đầu vào nếu cần kiểm tra ảnh hưởng.

## 🌍 Ứng dụng

- Phân tích phản hồi dùng ngữ cảnh hai phía để biểu diễn từng vị trí.
- Dịch máy liên kết từ đang sinh với các vị trí nguồn.
- Hệ thống sinh mã dùng mặt nạ nhân quả khi dự đoán token tiếp theo.

## 📝 Tóm tắt

Q so với K để lấy trọng số trên V. Mask quy định khóa hợp lệ. Vị trí cung cấp tín hiệu thứ tự, nhiều head tạo các đường trộn song song.

```text
X → chiếu Q, K, V → Q nhân K chuyển vị → chia căn d_k
                  → áp mặt nạ → softmax theo khóa → nhân V
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Q dùng để làm gì? A. Đếm pad · B. So với K để hỏi vị trí phù hợp · C. Đo F1 · D. Chọn seed
2. Softmax chuẩn hóa theo trục nào? A. Batch · B. Head · C. Khóa của từng truy vấn · D. Chiều vector V
3. Mặt nạ nhân quả chặn gì? A. Vị trí tương lai · B. Mọi vị trí trước · C. Mọi giá trị V · D. Tất cả token đặc biệt
4. Thông tin vị trí giúp làm gì? A. Chọn GPU · B. Đổi nhãn · C. Xóa token · D. Phân biệt thứ tự

**Vận dụng**

5. Hai khóa có điểm bằng nhau, đều được nhìn. Trọng số? A. (1,1) · B. (0,5; 0,5) · C. (0,0) · D. (1,0)
6. Hàng 0 chỉ thấy khóa 0, V của khóa ấy là (2,0). Đầu ra? A. (1,0) · B. (0,4) · C. (2,0) · D. (2,4)
7. Score 2 và $d_k=4$. Sau chia căn được gì? A. 1 · B. 2 · C. 0,5 · D. 4
8. Mask đệm xác định khóa thứ hai là pad. Hàng thật nên gán trọng số nào cho khóa đó? A. 1 · B. 0,5 · C. Theo độ dài · D. 0

**Phân tích**

9. Vì sao đối chiếu cùng mask với hai API phải đọc tài liệu? A. Hai API luôn đồng nghĩa · B. Bool `True` có thể mang hai nghĩa · C. Số chiều V luôn đổi · D. Không dùng được bool
10. Một truy vấn bị chặn mọi khóa trong softmax thủ công. Xử lý thế nào? A. Xem là phân bố đều · B. Nhân chiều · C. Bỏ qua truy vấn đệm hoặc đảm bảo khóa hợp lệ · D. Đổi precision

## 🛠️ Thực hành


1. **Cơ bản.** Bỏ `allow` khỏi phép tính Ô 1. In hàng 0 trước và sau, rồi giải thích vì sao đầu ra đổi.
2. **Trung bình.** Trong 10 câu đầu [UIT-VSFC validation](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback), chọn câu ngắn nhất và dài nhất theo số token. Dùng Ô 1 [NLP1.8](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md) để nạp dữ liệu và Ô 2 [NLP2.4](bai_nlp2.04_token_con_bpe_wordpiece_unigram.md) để có mBERT. Gợi ý tạo tensor mask đệm rồi kiểm tra trọng số ở khóa pad với điểm giống nhau.
3. **Thử thách.** Thiết kế phép kiểm tra bất biến của decoder khi sửa token tương lai. Đạt khi có một hàng bị ảnh hưởng và một hàng giữ nguyên, kèm sai số so tensor.

```python
# TODO 1: So weights và scores.softmax(dim=-1).
# TODO 2: Dùng attention_mask để chặn các khóa pad của hai câu.
# TODO 3: Sửa một token tương lai rồi kiểm tra đầu ra phần tiền tố.
tolerance = 1e-6
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Q so với gì? | K. |
| V dùng ở đâu? | Trong tổng có trọng số đầu ra. |
| Mask nhân quả chặn gì? | Khóa tương lai. |
| Mask đệm dựa vào gì? | Vị trí thật và vị trí pad. |
| Vì sao cần thông tin vị trí? | Để phân biệt thứ tự hoặc khoảng cách. |

## 🚀 Sang bài sau

Encoder, decoder và encoder–decoder dùng các đường chú ý khác nhau. [NLP2.6](bai_nlp2.06_encoder_decoder.md) nối từng đường với mục tiêu huấn luyện.

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Q và K cho điểm. A, C và D thuộc các thao tác khác.
2. **C.** Mỗi truy vấn có một phân bố trên khóa. A, B và D không phải tập lựa chọn của truy vấn.
3. **A.** Nó chặn nhìn về sau. B ngược hướng, C và D không mô tả điều kiện vị trí.
4. **D.** Nó mang thứ tự hoặc khoảng cách. A, B và C là việc khác.
5. **B.** Softmax chia đều tổng 1. A có tổng 2, C có tổng 0, D bỏ một khóa.
6. **C.** Trọng số 1 nhân V được phép. A nhầm với mask, B chọn khóa kia, D cộng cả hai.
7. **A.** Chia 2 cho căn 4. B bỏ chia, C chia trực tiếp cho 4, D chọn kích thước.
8. **D.** Khóa đệm bị chặn. A và B vẫn dùng pad, C không đảm bảo loại pad.
9. **B.** Quy ước có thể ngược. A bỏ khác biệt, C không bắt buộc, D sai với hai API trong bài.
10. **C.** Hàng toàn $-infty$ không tạo phân bố hợp lệ qua softmax thông thường. A suy diễn sai, B và D chưa sửa mask.

### Lời giải thực hành


1. Hàng 0 đổi từ `[1,0]` thành khoảng `[0.670,0.330]`. Đầu ra đổi từ `[2,0]` thành khoảng `[1.340,1.321]` vì khóa 1 cũng góp V.
2. Chạy với `source` của NLP1.8, Ô 2 NLP2.4 và Ô 1 bài này. Reset padding sau khi lấy batch. Với điểm đều, mỗi khóa thật có trọng số bằng nhau, khóa pad bằng 0.
3. Với ba vị trí thật, sửa hàng cuối của $K,V$. Hàng 0 và 1 giữ nguyên dưới mask nhân quả, còn hàng 2 có thể đổi. Dùng cùng phép chiếu và `torch.testing.assert_close` cho hai hàng đầu.

```python
bert = tokenizers["mBERT"]
texts = source["validation"]["sentence"][:10]
ordered = sorted(texts, key=lambda text: len(bert.encode(text).ids))
bert.enable_padding(pad_id=bert.token_to_id("[PAD]"), pad_token="[PAD]")
batch = bert.encode_batch([ordered[0], ordered[-1]])
bert.no_padding()
real = torch.tensor([row.attention_mask for row in batch], dtype=torch.bool)
uniform_scores = torch.zeros((real.shape[0], 1, real.shape[1]))
weights = uniform_scores.masked_fill(~real[:, None, :], -torch.inf)
weights = weights.softmax(dim=-1).squeeze(1)
assert real.logical_not().any()
assert (weights[~real] == 0).all()
print(tuple(real.shape), "số vị trí pad:", int((~real).sum()))
```
