# Bài 3.11 – Tổng quan RNN/LSTM

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 1 buổi (2–3 giờ) · Hình thức mở đầu: *So sánh ví von*

> 🧭 **Bài tổng quan.** Mục tiêu là hiểu **dữ liệu chuỗi** cần gì, ý tưởng **trạng thái ẩn**, vì sao **LSTM** ra đời, và chạy thử một ví dụ. RNN, LSTM, GRU cho văn bản sẽ học kỹ ở nhánh NLP (bài NLP2.3, NLP2.4).

## 🎯 Sau bài này bạn sẽ

- Nhận ra **dữ liệu chuỗi** và vì sao MLP/CNN thông thường không hợp với nó.
- Hiểu **RNN**: trạng thái ẩn (hidden state) truyền qua từng bước, tính tay được 3–5 bước.
- Giải thích bằng con số vì sao RNN thường **quên** thông tin xa (vanishing gradient theo thời gian).
- Hiểu ý tưởng **LSTM**: ô nhớ và 3 "cổng" chọn nhớ gì, quên gì.
- Dùng `nn.LSTM` dự báo bước tiếp theo của một chuỗi số, đọc đúng shape đầu vào/đầu ra.
- Biết giới hạn của RNN, là động lực ra đời của Attention (bài 3.12).

---

## 1. So sánh ví von: Đọc truyện và trí nhớ

Đọc câu này:

> *"Lan lớn lên ở Đà Lạt, học đại học ở Sài Gòn, rồi làm việc 5 năm ở Hà Nội. Món ăn Lan nhớ nhất là bánh căn của quê nhà. Lan nói giọng ..."*

Bạn đoán chữ tiếp theo là gì? Để đoán "giọng **Đà Lạt**" (hay giọng Lâm Đồng), bạn phải **nhớ** thông tin ở tận **đầu đoạn**, dù giữa chừng có Sài Gòn, Hà Nội chen vào.

Khi đọc, não bạn không xử lý từng chữ một cách độc lập. Bạn mang theo một **"bản tóm tắt trong đầu"** về những gì đã đọc, cập nhật nó sau mỗi chữ, và dùng nó để hiểu chữ tiếp theo.

```text
  "Lan"  →  [tóm tắt: có người tên Lan]
  "lớn lên ở Đà Lạt" → [tóm tắt: Lan, quê Đà Lạt]
  "học ... Sài Gòn"  → [tóm tắt: Lan, quê Đà Lạt, từng học ở Sài Gòn]
  ...
  "nói giọng"        → dùng tóm tắt → "Đà Lạt"
```

**RNN** làm đúng như vậy: "bản tóm tắt trong đầu" chính là **trạng thái ẩn** (hidden state). Và cũng như con người, RNN đơn giản có xu hướng **quên dần** những gì ở xa. LSTM là phiên bản có **trí nhớ tốt hơn**.

---

## 2. Dữ liệu chuỗi

### 2.1. Thứ tự mang ý nghĩa

| Dữ liệu | Mỗi "bước" là | Ví dụ bài toán |
|---|---|---|
| Văn bản | Một từ (hoặc một phần của từ) | Phân tích cảm xúc bình luận, dịch máy |
| Giọng nói | Một đoạn âm thanh vài mili giây | Chuyển giọng nói thành chữ |
| Chuỗi thời gian | Một ngày / một giờ | Dự báo doanh số, nhu cầu điện, giá cổ phiếu |
| Hành vi người dùng | Một lần click / một sản phẩm đã xem | Gợi ý sản phẩm tiếp theo |
| Cảm biến | Một lần đo | Phát hiện máy móc sắp hỏng |

"Chó cắn người" và "Người cắn chó" có **cùng các từ** nhưng nghĩa hoàn toàn khác. **Thứ tự** là thông tin.

### 2.2. Vì sao MLP không hợp?

1. **Độ dài thay đổi:** bình luận có 5 từ, có 200 từ. MLP cần số đầu vào **cố định**.
2. **Không dùng chung kiến thức theo vị trí:** MLP học "từ 'tệ' ở vị trí 3 là tiêu cực" riêng với "từ 'tệ' ở vị trí 17". Giống vấn đề của MLP với ảnh (bài 3.10), nhưng theo chiều **thời gian**.

**Ý tưởng của RNN:** dùng **cùng một bộ trọng số** ở mọi bước (giống CNN dùng chung kernel ở mọi vị trí), và truyền một **trạng thái ẩn** từ bước này sang bước sau.

---

## 3. RNN: mạng nơ-ron hồi quy

### 3.1. Công thức

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| RNN (Recurrent Neural Network) | Mạng nơ-ron hồi quy | Mạng xử lý chuỗi từng bước, mang theo trạng thái ẩn | Đọc bình luận từng từ |
| Time step | Bước thời gian | Một phần tử của chuỗi | Một từ, một ngày |
| Hidden state (h) | Trạng thái ẩn | Vector "tóm tắt" những gì đã thấy đến bước hiện tại | h₃ tóm tắt 3 từ đầu |
| Sequence length | Độ dài chuỗi | Số bước của chuỗi | Bình luận 20 từ |
| Unrolling | Trải ra theo thời gian | Vẽ RNN thành chuỗi các bản sao nối nhau, mỗi bước một bản | Hình ở mục 3.2 |

Tại mỗi bước t:

```text
  hₜ = tanh(W_x · xₜ + W_h · hₜ₋₁ + b)
```

| Ký hiệu | Ý nghĩa |
|---|---|
| xₜ | Đầu vào ở bước t (ví dụ: vector của một từ, doanh số ngày t) |
| hₜ₋₁ | Trạng thái ẩn của bước trước (bắt đầu h₀ = 0) |
| W_x | Trọng số cho đầu vào mới |
| W_h | Trọng số cho "trí nhớ cũ" |
| tanh | Hàm kích hoạt (bài 3.2), giữ h trong khoảng (−1, 1) |

**Đọc bằng lời:** trạng thái mới = trộn **thông tin mới** (xₜ) với **trí nhớ cũ** (hₜ₋₁), rồi "nén" lại bằng tanh. W_x, W_h, b **giống nhau ở mọi bước**.

### 3.2. Trải ra theo thời gian

```text
         x₁           x₂           x₃                 xₜ
         │            │            │                  │
         ▼            ▼            ▼                  ▼
  h₀ ─► [RNN] ─ h₁ ─► [RNN] ─ h₂ ─► [RNN] ─ h₃ ─► ... [RNN] ─► hₜ ─► dự đoán
         ▲            ▲            ▲                  ▲
         └────────────┴── CÙNG W_x, W_h, b ──────────┘
```

Với bài toán "đọc cả chuỗi rồi kết luận" (cảm xúc bình luận, dự báo ngày mai), ta lấy **hₜ cuối cùng** đưa qua một lớp `Linear` để ra dự đoán.

### 3.3. Tính tay: trí nhớ phai dần

RNN 1 chiều (mọi thứ là số vô hướng): W_x = 0,5; W_h = 0,8; b = 0. Chuỗi đầu vào: x = [1; 0; 0; 0; 0], tức là có **một sự kiện ở bước 1**, rồi im lặng.

| Bước t | xₜ | Tính | hₜ |
|---|---|---|---|
| 1 | 1 | tanh(0,5 × 1 + 0,8 × 0) = tanh(0,5) | **0,4621** |
| 2 | 0 | tanh(0,5 × 0 + 0,8 × 0,4621) = tanh(0,3697) | **0,3537** |
| 3 | 0 | tanh(0,8 × 0,3537) = tanh(0,2830) | **0,2757** |
| 4 | 0 | tanh(0,8 × 0,2757) | **0,2170** |
| 5 | 0 | tanh(0,8 × 0,2170) | **0,1719** |

```python
import numpy as np

h = 0.0
for t, x in enumerate([1, 0, 0, 0, 0], start=1):
    h = np.tanh(0.5 * x + 0.8 * h)          # công thức RNN với số vô hướng
    print(t, x, round(h, 4))
```

**Kết quả mẫu:**

```text
1 1 0.4621
2 0 0.3537
3 0 0.2757
4 0 0.217
5 0 0.1719
```

**Đọc kết quả:** dấu vết của sự kiện ở bước 1 **giảm khoảng 20–25% mỗi bước**. Sau 5 bước chỉ còn 37% so với ban đầu. Sau 20–30 bước, gần như **biến mất**. RNN "nhớ" gần, "quên" xa.

---

## 4. Vấn đề: gradient biến mất theo thời gian

Huấn luyện RNN cũng bằng backprop (bài 3.4), nhưng đi ngược **qua từng bước thời gian** (gọi là *Backpropagation Through Time*). Muốn biết x₁ ảnh hưởng đến dự đoán ở bước 50 ra sao, gradient phải đi ngược qua **49 lần** nhân với W_h và đạo hàm của tanh.

Giả sử mỗi lần nhân với khoảng 0,8:

```text
  0,8¹⁰ ≈ 0,107        (sau 10 bước: còn ~11%)
  0,8⁵⁰ ≈ 0,0000143    (sau 50 bước: gần như bằng 0)
```

Đây chính là **vanishing gradient** của bài 3.4 (mục 8), nhưng theo chiều **thời gian** thay vì theo chiều sâu. Hậu quả: RNN đơn giản **không học được** các quan hệ xa như "giọng Đà Lạt" ở mục 1.

Ngược lại, nếu số nhân lớn hơn 1, gradient **bùng nổ** (exploding gradient), loss nhảy thành `nan`. Cách chữa phổ biến: **gradient clipping** (cắt gradient khi độ lớn vượt ngưỡng), PyTorch có sẵn `torch.nn.utils.clip_grad_norm_`.

---

## 5. LSTM: trí nhớ có chọn lọc

### 5.1. Ý tưởng

**LSTM (Long Short-Term Memory)** thêm vào RNN một **ô nhớ** (cell state, ký hiệu c) chạy dọc theo chuỗi như một **băng chuyền**. Thông tin có thể đi trên băng chuyền này qua nhiều bước mà **gần như không bị nhân nhỏ đi**. Ba **cổng** (gate) điều khiển băng chuyền:

```text
             ┌───────────────── ô nhớ c (băng chuyền) ─────────────────┐
  cₜ₋₁ ──────┤ × cổng QUÊN ──── + cổng NHẬP × thông tin mới ───────────├──── cₜ
             └───────────────────────────────────────┬─────────────────┘
                                                     │ × cổng XUẤT
                                                     ▼
                                                     hₜ  (đầu ra của bước này)
```

| Cổng | Câu hỏi nó trả lời | Ví dụ trong đoạn văn về Lan |
|---|---|---|
| **Forget gate** (cổng quên) | Xóa bớt gì khỏi trí nhớ? | Gặp câu chuyện về một người mới → quên bớt thông tin về Lan |
| **Input gate** (cổng nhập) | Ghi thêm gì vào trí nhớ? | "lớn lên ở Đà Lạt" → ghi "quê: Đà Lạt" |
| **Output gate** (cổng xuất) | Lúc này cần lấy gì từ trí nhớ ra dùng? | "nói giọng ..." → lấy "quê" ra |

Mỗi cổng là một lớp nhỏ có **sigmoid** (bài 3.2), cho ra số từ 0 (đóng hẳn) đến 1 (mở hẳn). Mạng **tự học** khi nào mở, khi nào đóng.

**Vì sao LSTM nhớ lâu hơn?** Ô nhớ được cập nhật bằng **phép cộng** (cₜ = cổng_quên × cₜ₋₁ + ...), không bị ép qua tanh và nhân với W mỗi bước như hₜ của RNN. Khi cổng quên gần bằng 1, thông tin (và gradient) đi qua rất nhiều bước gần như **nguyên vẹn**. Ý tưởng "đường tắt bằng phép cộng" này cũng là bí quyết của ResNet (bài CV2.3).

### 5.2. GRU: phiên bản gọn

**GRU (Gated Recurrent Unit)** gộp thành 2 cổng, không có ô nhớ riêng. Ít tham số hơn LSTM, tốc độ nhanh hơn, kết quả thường tương đương. Trong PyTorch: `nn.GRU`, cách dùng giống hệt `nn.LSTM`.

---

## 6. Thực hành: dự báo chuỗi số bằng `nn.LSTM`

### 6.1. Bài toán

Chuỗi giả lập **doanh số theo ngày** của một cửa hàng: một chu kỳ dài 50 ngày + một chu kỳ ngắn 13 ngày + nhiễu ngẫu nhiên. Nhìn **30 ngày gần nhất**, dự báo **ngày tiếp theo**.

```python
import torch
from torch import nn

torch.manual_seed(42)
rng = np.random.default_rng(0)
t = np.arange(2000)
chuoi = (np.sin(2 * np.pi * t / 50) + 0.5 * np.sin(2 * np.pi * t / 13)
         + rng.normal(0, 0.1, len(t))).astype(np.float32)        # nhiễu có độ lệch chuẩn 0,1

W = 30                                                            # cửa sổ: nhìn 30 ngày
X = np.stack([chuoi[i:i + W] for i in range(len(chuoi) - W)])     # mỗi hàng: 30 ngày liên tiếp
y = chuoi[W:]                                                     # đáp án: ngày ngay sau cửa sổ
print(X.shape, y.shape)

# Chia THEO THỜI GIAN, không xáo trộn khi chia (bài 2.17, bài 3.6 mục 6.2)
Xtr, ytr = X[:1400], y[:1400]
Xval, yval = X[1400:1600], y[1400:1600]
Xte, yte = X[1600:], y[1600:]
print(len(Xtr), len(Xval), len(Xte))
```

**Kết quả mẫu:**

```text
(1970, 30) (1970,)
1400 200 370
```

### 6.2. Mốc so sánh

Cách dự báo "ngây thơ" nhất: **ngày mai giống hôm nay**.

```python
mse_moc = ((Xte[:, -1] - yte) ** 2).mean()
print("MSE mốc (lặp lại ngày cuối):", round(mse_moc, 4))
```

**Kết quả mẫu:**

```text
MSE mốc (lặp lại ngày cuối): 0.0597
```

### 6.3. Mô hình và shape

```python
class LSTMDuBao(nn.Module):
    def __init__(self, so_an=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=so_an, batch_first=True)  # mỗi bước có 1 số
        self.ra = nn.Linear(so_an, 1)
    def forward(self, x):                       # x: (batch, độ dài chuỗi, số đặc trưng mỗi bước)
        out, (h, c) = self.lstm(x)              # out: h ở MỌI bước; h, c: trạng thái ở bước CUỐI
        return self.ra(out[:, -1, :])           # lấy h của bước cuối → dự báo

mh = LSTMDuBao()
xb = torch.tensor(Xtr[:4]).unsqueeze(-1)        # (4, 30) → (4, 30, 1)
out, (h, c) = mh.lstm(xb)
print("vào:", xb.shape, "| out:", out.shape, "| h:", h.shape, "| c:", c.shape, "| dự báo:", mh(xb).shape)
print("Tham số:", sum(p.numel() for p in mh.parameters()))
```

**Kết quả mẫu:**

```text
vào: torch.Size([4, 30, 1]) | out: torch.Size([4, 30, 32]) | h: torch.Size([1, 4, 32]) | c: torch.Size([1, 4, 32]) | dự báo: torch.Size([4, 1])
Tham số: 4513
```

| Tensor | Shape | Ý nghĩa |
|---|---|---|
| Đầu vào | (batch, độ dài, đặc trưng) = (4, 30, 1) | 4 chuỗi, mỗi chuỗi 30 bước, mỗi bước 1 số. Cần `batch_first=True` |
| `out` | (4, 30, 32) | Trạng thái ẩn ở **từng** bước, mỗi trạng thái 32 chiều |
| `h`, `c` | (1, 4, 32) | Trạng thái ẩn và ô nhớ ở bước **cuối**. Chiều đầu là số lớp LSTM xếp chồng |

`out[:, -1, :]` chính là `h[0]`: trạng thái ẩn ở bước cuối.

**Tham số:** LSTM có 4 khối (3 cổng + thông tin mới), mỗi khối nhìn cả x (1 chiều) và h (32 chiều): 4 × 32 × (1 + 32) + 2 × 4 × 32 (bias) = 4.224 + 256 = 4.480. Cộng lớp `Linear` 33 → **4.513** ✓.

### 6.4. Huấn luyện

Dùng lại vòng lặp 5 bước của bài 3.9:

```python
from torch.utils.data import TensorDataset, DataLoader

train_loader = DataLoader(TensorDataset(torch.tensor(Xtr).unsqueeze(-1), torch.tensor(ytr).reshape(-1, 1)),
                          batch_size=32, shuffle=True)      # xáo thứ tự CÁC CỬA SỔ trong train: được phép
Xv = torch.tensor(Xval).unsqueeze(-1); yv = torch.tensor(yval).reshape(-1, 1)
opt = torch.optim.Adam(mh.parameters(), lr=1e-2)
loss_fn = nn.MSELoss()

for epoch in range(1, 31):
    mh.train()
    for Xb, yb in train_loader:
        loss = loss_fn(mh(Xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    mh.eval()
    with torch.no_grad():
        val_loss = loss_fn(mh(Xv), yv).item()
    if epoch in [1, 5, 10, 20, 30]:
        print(f"epoch {epoch:>2} | val MSE {val_loss:.4f}")

with torch.no_grad():
    du_bao = mh(torch.tensor(Xte).unsqueeze(-1)).ravel().numpy()
print("MSE test LSTM:", round(((du_bao - yte) ** 2).mean(), 4))
print("Thật:   ", np.round(yte[:5], 3))
print("Dự báo: ", np.round(du_bao[:5], 3))
```

**Kết quả mẫu:**

```text
epoch  1 | val MSE 0.0371
epoch  5 | val MSE 0.0245
epoch 10 | val MSE 0.0157
epoch 20 | val MSE 0.0167
epoch 30 | val MSE 0.0178
MSE test LSTM: 0.0186
Thật:    [-0.275 -0.575 -0.793 -1.099 -1.334]
Dự báo:  [-0.212 -0.517 -0.851 -1.121 -1.335]
```

**Đọc kết quả:**
- LSTM giảm sai số còn **khoảng 1/3** so với mốc (0,0186 so với 0,0597). Dự báo bám sát giá trị thật.
- **Giới hạn dưới:** nhiễu có độ lệch chuẩn 0,1, tức phương sai **0,01**. Không mô hình nào đoán được nhiễu ngẫu nhiên, nên MSE không thể xuống dưới khoảng 0,01. LSTM đang ở 0,0186, khá gần.
- Val MSE tốt nhất ở epoch 10 rồi nhích lên: nên thêm Early Stopping (bài 3.7).

### 6.5. Một sự thật nên biết

Thử một **MLP** đơn giản [30 → 32 → 1] trên đúng 30 ngày đó (coi 30 ngày như 30 đặc trưng): MSE test khoảng **0,0173**, ngang hoặc nhỉnh hơn LSTM một chút.

Không phải LSTM kém. Bài toán này có **cửa sổ cố định, ngắn**, nên MLP xử lý được. LSTM phát huy khi:
- Chuỗi có **độ dài thay đổi** (bình luận 5 từ hay 200 từ).
- Cần nhớ thông tin **rất xa** (câu chuyện về Lan).
- Cần xử lý **liên tục** từng bước khi dữ liệu mới đến (nhận dạng giọng nói trực tiếp).

Với chuỗi thời gian dạng bảng thực tế, Gradient Boosting trên các đặc trưng tự tạo (giá trị trễ, trung bình trượt, bài 2.16) cũng thường là đối thủ rất mạnh. **Luôn so với mốc và với mô hình đơn giản.**

---

## 7. Giới hạn của RNN/LSTM: động lực cho Attention

| Giới hạn | Giải thích |
|---|---|
| **Tuần tự, khó song song** | Muốn tính h₁₀₀ phải tính xong h₉₉. GPU (giỏi tính song song) không phát huy hết sức |
| **Nút cổ chai thông tin** | Cả đoạn văn 500 từ bị nén vào **một** vector h cuối cùng có vài trăm số |
| **Vẫn khó nhớ rất xa** | LSTM tốt hơn RNN nhiều, nhưng với chuỗi hàng nghìn bước vẫn quên |

**Câu hỏi dẫn sang bài 3.12:** thay vì nén mọi thứ vào một vector rồi hy vọng nó nhớ, sao không cho mô hình **nhìn lại trực tiếp** bất kỳ từ nào trong câu, vào bất kỳ lúc nào cần? Đó chính là **Attention**.

---

## 8. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Quên `batch_first=True` | Mô hình chạy nhưng học sai: PyTorch mặc định hiểu shape là (độ dài, batch, đặc trưng) | Đặt `batch_first=True` hoặc đổi chiều dữ liệu cho đúng |
| Thiếu chiều đặc trưng: (batch, 30) thay vì (batch, 30, 1) | Lỗi về số chiều đầu vào | `.unsqueeze(-1)` |
| Xáo trộn khi **chia** train/test chuỗi thời gian | Kết quả test đẹp bất thường (dùng tương lai đoán quá khứ) | Chia theo thời gian; chỉ xáo các cửa sổ **bên trong** train |
| Lấy `h` thay vì `out[:, -1]` với LSTM nhiều lớp mà nhầm chiều | Shape (số lớp, batch, ẩn) không khớp Linear | `h[-1]` là lớp trên cùng ở bước cuối |
| Loss thành `nan` với chuỗi dài | Exploding gradient | Gradient clipping: `clip_grad_norm_(model.parameters(), 1.0)` |
| Không so với mốc | Tưởng mô hình tốt, thật ra chỉ bằng "ngày mai giống hôm nay" | Luôn tính MSE của mốc ngây thơ |

---

## 9. Ứng dụng trong thực tế

- **Bàn phím điện thoại:** gợi ý từ tiếp theo khi gõ tin nhắn. Nhiều hệ thống thế hệ trước dùng LSTM vì nhỏ gọn, chạy được ngay trên điện thoại.
- **Năng lượng, bán lẻ:** dự báo nhu cầu điện theo giờ, nhu cầu hàng hóa theo ngày để lên kế hoạch nhập hàng.
- **Nhận dạng giọng nói, dịch máy:** trước năm 2017, các hệ thống mạnh nhất phần lớn dùng LSTM (mô hình Seq2Seq, bài NLP2.4). Ngày nay phần lớn đã chuyển sang Transformer (bài 3.12).
- **Công nghiệp:** phân tích chuỗi tín hiệu cảm biến rung, nhiệt độ để cảnh báo máy móc sắp hỏng (bảo trì dự đoán).

---

## 10. Tóm tắt

1. Dữ liệu chuỗi: thứ tự mang ý nghĩa, độ dài có thể thay đổi.
2. RNN: hₜ = tanh(W_x·xₜ + W_h·hₜ₋₁ + b), cùng trọng số ở mọi bước.
3. Trạng thái ẩn = "bản tóm tắt" những gì đã thấy; dùng h cuối để dự đoán.
4. RNN quên xa: thông tin và gradient bị nhân nhỏ qua mỗi bước (0,8⁵⁰ ≈ 0).
5. LSTM: ô nhớ cập nhật bằng phép cộng + 3 cổng (quên, nhập, xuất) → nhớ lâu hơn. GRU: bản gọn 2 cổng.
6. `nn.LSTM(batch_first=True)`: vào (batch, độ dài, đặc trưng); `out` mọi bước, `h, c` bước cuối.
7. Giới hạn: tuần tự, nút cổ chai một vector → động lực của Attention.

```text
                          RNN / LSTM
                              │
      ┌───────────────────────┼─────────────────────────┐
   RNN                     LSTM / GRU                Thực hành & giới hạn
   h = tanh(Wx·x + Wh·h)   ô nhớ + 3 cổng            (batch, độ dài, đặc trưng)
   cùng W mọi bước         cộng thay vì nhân         chia theo thời gian, so mốc
   quên xa, grad biến mất  nhớ lâu hơn               tuần tự, nút cổ chai → Attention
```

**Học kỹ ở nhánh NLP:** RNN, LSTM, GRU cho văn bản (NLP2.3), Seq2Seq (NLP2.4).

---

## 11. Bài tập

1. **Tính tay** 3 bước RNN với W_x = 1, W_h = 0,5, b = 0, chuỗi x = [1; −1; 1], h₀ = 0.
2. Với W_h hiệu dụng khoảng 0,9 mỗi bước, sau bao nhiêu bước thì tín hiệu còn dưới 1% ban đầu? (Gợi ý: giải 0,9ⁿ < 0,01.)
3. Tính số tham số của `nn.LSTM(input_size=10, hidden_size=64)` và của `nn.GRU` cùng kích thước. (Gợi ý: GRU có 3 khối thay vì 4.)
4. Thay `nn.LSTM` bằng `nn.RNN` trong mục 6.3 (chú ý: `nn.RNN` trả về `out, h`, không có `c`). Huấn luyện lại. MSE test thay đổi thế nào?
5. **Thử thách:** dự báo **nhiều bước**: dùng mô hình ở mục 6, dự báo ngày 1, rồi đưa chính dự báo đó vào cửa sổ để dự báo ngày 2, ... đến ngày 50. Vẽ dự báo so với giá trị thật. Sai số thay đổi thế nào khi dự báo càng xa?

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. - h₁ = tanh(1 × 1 + 0,5 × 0) = tanh(1) ≈ **0,7616**
   - h₂ = tanh(1 × (−1) + 0,5 × 0,7616) = tanh(−0,6192) ≈ **−0,5506**
   - h₃ = tanh(1 × 1 + 0,5 × (−0,5506)) = tanh(0,7247) ≈ **0,6198**
2. n > log(0,01) / log(0,9) = −4,605 / −0,1054 ≈ **43,7** → sau **44 bước**. Dù W_h = 0,9 (khá gần 1), RNN vẫn quên gần hết sau khoảng 44 bước.
3. LSTM: 4 khối × 64 × (10 + 64) + 2 × 4 × 64 = 18.944 + 512 = **19.456**. GRU: 3 khối × 64 × (10 + 64) + 2 × 3 × 64 = 14.208 + 384 = **14.592** (ít hơn 25%). Kiểm tra: `sum(p.numel() for p in nn.LSTM(10, 64).parameters())`.
4. Code: trong `__init__`, `self.lstm = nn.RNN(input_size=1, hidden_size=so_an, batch_first=True)`; trong `forward`, `out, h = self.lstm(x)`. Kết quả mẫu: RNN chỉ có **1.153** tham số, val MSE giảm chậm và dao động hơn (0,0419 → 0,0346 → 0,0351 → 0,0191), **MSE test 0,0215**, kém LSTM (0,0186) một chút nhưng vẫn tốt hơn mốc nhiều. Với cửa sổ chỉ 30 bước, RNN vẫn học được. Khác biệt giữa RNN và LSTM lộ rõ khi chuỗi **dài hơn nhiều** (thử W = 200).
5. Gợi ý:
```python
cua_so = list(Xte[0])                       # 30 ngày thật đầu tiên của test
du_bao_xa = []
mh.eval()
with torch.no_grad():
    for buoc in range(50):
        x = torch.tensor(cua_so[-30:], dtype=torch.float32).reshape(1, 30, 1)
        p = mh(x).item()
        du_bao_xa.append(p)
        cua_so.append(p)                    # đưa DỰ BÁO vào làm đầu vào cho bước sau
plt.plot(yte[:50], label="thật"); plt.plot(du_bao_xa, label="dự báo nhiều bước"); plt.legend(); plt.show()
```
   Dự báo những ngày đầu bám sát, nhưng **sai số tích lũy** dần: mỗi dự báo hơi sai lại trở thành đầu vào cho bước sau. Càng xa, đường dự báo càng lệch pha hoặc mượt dần (mô hình không đoán được nhiễu, nên "dự báo trung bình"). Đây là thách thức thật của dự báo dài hạn.

---

## 12. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Dữ liệu chuỗi có đặc điểm gì? | Thứ tự mang ý nghĩa; độ dài có thể thay đổi. |
| Công thức RNN? | hₜ = tanh(W_x·xₜ + W_h·hₜ₋₁ + b). |
| Trạng thái ẩn là gì? | Vector tóm tắt những gì mô hình đã thấy đến bước hiện tại. |
| Vì sao RNN quên thông tin xa? | Thông tin và gradient bị nhân nhỏ qua mỗi bước (vanishing gradient theo thời gian). |
| LSTM có thêm gì so với RNN? | Ô nhớ (cell state) cập nhật bằng phép cộng, và 3 cổng: quên, nhập, xuất. |
| GRU khác LSTM thế nào? | 2 cổng, không có ô nhớ riêng, ít tham số hơn, kết quả thường tương đương. |
| Shape đầu vào `nn.LSTM(batch_first=True)`? | (batch, độ dài chuỗi, số đặc trưng mỗi bước). |
| `out` và `h` của LSTM khác nhau thế nào? | `out`: trạng thái ẩn ở mọi bước; `h`: chỉ ở bước cuối (theo từng lớp). |
| Chia train/test chuỗi thời gian thế nào? | Theo thời gian, không xáo trộn khi chia. |
| Hai giới hạn lớn của RNN dẫn tới Attention? | Xử lý tuần tự (chậm), nén cả chuỗi vào một vector (nút cổ chai). |

**Bài tiếp theo:** 3.12 – Tổng quan Attention/Transformer: cho mô hình "nhìn lại" mọi từ trong câu.
