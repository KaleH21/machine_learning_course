# Bài 3.1 – Perceptron: nơ-ron nhân tạo đầu tiên

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 1 buổi (2–3 giờ) · Hình thức mở đầu: *Câu chuyện*

## 🎯 Sau bài này bạn sẽ

- Hiểu một **nơ-ron nhân tạo** làm gì: nhân, cộng, rồi quyết định.
- Tính tay được đầu ra của một Perceptron với số cụ thể.
- Hiểu **quy tắc học của Perceptron**: sai thì nhích trọng số, và tính tay được vài bước.
- Tự viết class `Perceptron` bằng NumPy, cho nó học cổng AND, OR và dữ liệu ung thư vú thật.
- Thấy tận mắt giới hạn lớn nhất của Perceptron: **không học được XOR**. Đây là lý do mạng nhiều lớp ra đời (bài 3.2).

---

## 1. Câu chuyện: "Bộ não điện tử" năm 1958

Năm 1958, nhà tâm lý học Frank Rosenblatt (Mỹ) giới thiệu **Perceptron**: một cỗ máy học được cách phân biệt các hình đơn giản bằng cách tự chỉnh các "núm vặn" bên trong. Báo chí thời đó rất phấn khích, có tờ báo còn viết rằng máy này một ngày nào đó sẽ biết đi, biết nói, biết nhìn.

Mười một năm sau (1969), Marvin Minsky và Seymour Papert xuất bản cuốn sách *Perceptrons*. Trong đó họ chỉ ra một bài toán **rất nhỏ** mà Perceptron một lớp không bao giờ giải được: **XOR**. Sự hào hứng nguội đi, tiền tài trợ cho nghiên cứu mạng nơ-ron giảm mạnh trong nhiều năm.

Câu chuyện có hậu: lời giải là **ghép nhiều nơ-ron thành nhiều lớp** và tìm cách huấn luyện chúng (backpropagation, bài 3.4). Đó chính là Deep Learning ngày nay.

Bài này ta sẽ đi lại con đường đó: xây Perceptron, cho nó học, rồi tự tay thấy nó thất bại với XOR.

---

## 2. Từ nơ-ron sinh học đến nơ-ron nhân tạo

### 2.1. Nơ-ron sinh học (rất đơn giản hóa)

```text
   Tín hiệu vào            Thân tế bào             Tín hiệu ra
  (từ nơ-ron khác)       (cộng dồn tín hiệu)
   ──► nhánh 1 ──┐
   ──► nhánh 2 ──┼──►  [ tổng có đủ mạnh? ] ──► "phát xung" hoặc im lặng
   ──► nhánh 3 ──┘
```

Mỗi nhánh vào có "độ nhạy" khác nhau. Nếu tổng tín hiệu vượt một ngưỡng, nơ-ron phát xung đi tiếp.

### 2.2. Nơ-ron nhân tạo

```text
   x₁ ──(w₁)──┐
              │
   x₂ ──(w₂)──┼──► z = w₁x₁ + w₂x₂ + b ──► ŷ = 1 nếu z ≥ 0, ngược lại 0
              │        (tổng có trọng số)        (hàm bậc thang)
         b ───┘
```

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| Input (x) | Đầu vào | Các con số mô tả một mẫu dữ liệu | Email có chữ "khuyến mãi" không (1/0) |
| Weight (w) | Trọng số | Mức độ quan trọng của từng đầu vào | Chữ "khuyến mãi" quan trọng gấp đôi "người gửi lạ" |
| Bias (b) | Độ lệch | Ngưỡng dễ hay khó "bật" của nơ-ron | b âm lớn: phải có nhiều bằng chứng mới kết luận spam |
| Weighted sum (z) | Tổng có trọng số | z = w·x + b, giống hệt Linear Regression (bài 2.2) | z = 2×1 + 1×0 − 1,5 = 0,5 |
| Step function | Hàm bậc thang | Biến z thành quyết định 0/1 | z ≥ 0 → 1 (spam), z < 0 → 0 |
| Perceptron | Perceptron | Một nơ-ron nhân tạo dùng hàm bậc thang, học bằng quy tắc sửa lỗi | Bộ lọc spam đơn giản |

> **Nối bài cũ:** `w·x + b` chính là **tích vô hướng** ở bài 1.8. Một nơ-ron, về mặt tính toán, chỉ là **một phép nhân vector cộng thêm một số**.

### 2.3. Tính thử: lọc email spam bằng tay

Hai đầu vào:
- x₁ = 1 nếu email có chữ "khuyến mãi", ngược lại 0.
- x₂ = 1 nếu người gửi không có trong danh bạ, ngược lại 0.

Chọn tay: w₁ = 2, w₂ = 1, b = −1,5.

| Email | x₁ | x₂ | z = 2x₁ + 1x₂ − 1,5 | ŷ | Đọc là |
|---|---|---|---|---|---|
| Thư sếp gửi, không khuyến mãi | 0 | 0 | −1,5 | 0 | Bình thường |
| Người lạ, không khuyến mãi | 0 | 1 | −0,5 | 0 | Bình thường |
| Shop quen gửi khuyến mãi | 1 | 0 | 0,5 | 1 | Spam |
| Người lạ gửi khuyến mãi | 1 | 1 | 1,5 | 1 | Spam |

**Đọc kết quả:**
- Vì w₁ = 2 lớn hơn w₂ = 1, chữ "khuyến mãi" một mình đã đủ "bật" nơ-ron, còn "người lạ" một mình thì chưa đủ.
- Đổi b thành −2,5: chỉ email có **cả hai** dấu hiệu mới bị coi là spam. **Bias điều chỉnh độ "khó tính"** của nơ-ron.

```python
import numpy as np

def perceptron_du_doan(x, w, b):
    z = x @ w + b                      # tổng có trọng số (tích vô hướng, bài 1.8)
    return np.where(z >= 0, 1, 0)      # hàm bậc thang: z >= 0 → 1, ngược lại 0

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])   # 4 email, mỗi hàng là [x1, x2]
w = np.array([2, 1])
print(perceptron_du_doan(X, w, b=-1.5))           # khó tính vừa phải
print(perceptron_du_doan(X, w, b=-2.5))           # khó tính hơn
```

**Kết quả mẫu:**

```text
[0 0 1 1]
[0 0 0 1]
```

---

## 3. Perceptron vẽ một đường thẳng

Điểm ranh giới là nơi z = 0, tức `w₁x₁ + w₂x₂ + b = 0`. Với 2 đầu vào, đây là phương trình một **đường thẳng**.

```text
  x₂ ▲
   1 ┤  ●(0,1)        ■(1,1)        ● = lớp 0 (bình thường)
     │          ╲                    ■ = lớp 1 (spam)
     │           ╲  ← 2x₁ + x₂ − 1,5 = 0
     │            ╲
   0 ┤  ●(0,0)     ╲  ■(1,0)
     └──┬───────────┬──────► x₁
        0           1
```

- Phía trên–phải đường thẳng: z > 0 → lớp 1.
- Phía dưới–trái: z < 0 → lớp 0.

> **So với Logistic Regression (bài 2.4):** cả hai đều tính `z = w·x + b` và đều vẽ một đường thẳng. Khác nhau ở bước cuối: Logistic dùng **sigmoid** để ra xác suất mượt từ 0 đến 1. Perceptron dùng **bậc thang**, chỉ ra 0 hoặc 1, không cho biết "chắc chắn bao nhiêu".

---

## 4. Perceptron học như thế nào?

### 4.1. Quy tắc học

Ở mục 2.3 ta **chọn tay** trọng số. Giờ ta muốn máy **tự tìm**. Quy tắc của Rosenblatt rất đơn giản: xét từng mẫu, nếu đoán sai thì nhích trọng số về phía đúng.

```text
  sai_so = y − ŷ                  (chỉ có thể là −1, 0 hoặc +1)
  w ← w + η · sai_so · x
  b ← b + η · sai_so
```

| Ký hiệu | Ý nghĩa |
|---|---|
| y | Nhãn thật (0 hoặc 1) |
| ŷ | Dự đoán của Perceptron (0 hoặc 1) |
| η (đọc "ê-ta") | Learning rate, độ lớn mỗi lần nhích (bài 1.9) |
| x | Đầu vào của mẫu đang xét |

**Đọc bằng lời:**
- Đoán đúng (sai_so = 0): không đổi gì.
- Thật là 1 mà đoán 0 (sai_so = +1): **cộng** x vào w, để lần sau z lớn hơn.
- Thật là 0 mà đoán 1 (sai_so = −1): **trừ** x khỏi w, để lần sau z nhỏ hơn.
- Đầu vào nào bằng 0 thì trọng số của nó không đổi (vì nhân với 0). Hợp lý: đầu vào đó không "góp phần" vào lỗi.

### 4.2. Tính tay: học cổng AND

Cổng **AND** ra 1 chỉ khi **cả hai** đầu vào bằng 1. Bắt đầu với w = [0, 0], b = 0, η = 1 (chọn η = 1 để số tròn, dễ tính).

**Epoch 1** (một lượt duyệt qua cả 4 mẫu):

| Mẫu x | y | z = w·x + b | ŷ | sai_so | w mới | b mới |
|---|---|---|---|---|---|---|
| [0, 0] | 0 | 0 | 1 | −1 | [0, 0] | −1 |
| [0, 1] | 0 | −1 | 0 | 0 | [0, 0] | −1 |
| [1, 0] | 0 | −1 | 0 | 0 | [0, 0] | −1 |
| [1, 1] | 1 | −1 | 0 | +1 | [1, 1] | 0 |

**Epoch 2:**

| Mẫu x | y | z = w·x + b | ŷ | sai_so | w mới | b mới |
|---|---|---|---|---|---|---|
| [0, 0] | 0 | 0 | 1 | −1 | [1, 1] | −1 |
| [0, 1] | 0 | 0 | 1 | −1 | [1, 0] | −2 |
| [1, 0] | 0 | −1 | 0 | 0 | [1, 0] | −2 |
| [1, 1] | 1 | −1 | 0 | +1 | [2, 1] | −1 |

Cứ thế tiếp tục. Đến **epoch 5**, trọng số dừng ở **w = [2, 1], b = −3** và không đổi nữa. Kiểm tra:

| x | z = 2x₁ + x₂ − 3 | ŷ | y |
|---|---|---|---|
| [0, 0] | −3 | 0 | 0 ✓ |
| [0, 1] | −2 | 0 | 0 ✓ |
| [1, 0] | −1 | 0 | 0 ✓ |
| [1, 1] | 0 | 1 | 1 ✓ |

Perceptron đã **tự tìm ra** một bộ trọng số đúng cho AND.

> **Định lý hội tụ Perceptron:** nếu dữ liệu **tách được bằng một đường thẳng** (linearly separable), quy tắc học trên **chắc chắn** dừng lại sau hữu hạn bước với một đường thẳng tách đúng tất cả. Nếu không tách được, nó sẽ chỉnh mãi không dừng.

---

## 5. Code: class Perceptron

```python
import numpy as np

class Perceptron:
    def __init__(self, lr=1.0, n_epochs=10):
        self.lr = lr                        # learning rate η
        self.n_epochs = n_epochs            # số lượt duyệt dữ liệu

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])       # mỗi đầu vào một trọng số, khởi tạo bằng 0
        self.b = 0.0
        self.so_loi = []                    # số mẫu đoán sai trong từng epoch
        for epoch in range(self.n_epochs):
            loi = 0
            for xi, yi in zip(X, y):        # xét lần lượt từng mẫu
                sai_so = yi - self.predict(xi)
                self.w = self.w + self.lr * sai_so * xi   # quy tắc học
                self.b = self.b + self.lr * sai_so
                loi += int(sai_so != 0)
            self.so_loi.append(loi)
        return self

    def predict(self, X):
        return np.where(X @ self.w + self.b >= 0, 1, 0)
```

Class này có `fit` và `predict` giống hệt các mô hình Scikit-learn (bài 2.1). Bạn đã biết viết class từ bài 1.2.

### 5.1. Học AND, OR và... XOR

```python
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
bang = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}

for ten, nhan in bang.items():
    y = np.array(nhan)
    p = Perceptron(n_epochs=10).fit(X, y)
    print(f"{ten}: w={p.w}, b={p.b}, du_doan={p.predict(X)}, so_loi={p.so_loi}")
```

**Kết quả mẫu:**

```text
AND: w=[2. 1.], b=-3.0, du_doan=[0 0 0 1], so_loi=[2, 3, 3, 2, 1, 0, 0, 0, 0, 0]
OR: w=[1. 1.], b=-1.0, du_doan=[0 1 1 1], so_loi=[2, 2, 1, 0, 0, 0, 0, 0, 0, 0]
XOR: w=[-1.  0.], b=0.0, du_doan=[1 1 0 0], so_loi=[3, 3, 4, 4, 4, 4, 4, 4, 4, 4]
```

**Đọc kết quả:**
- **AND:** khớp với bảng tính tay ở mục 4.2 (w = [2, 1], b = −3). Số lỗi về 0 từ epoch 6.
- **OR:** học xong chỉ sau 3 epoch.
- **XOR:** số lỗi **không bao giờ về 0**. Sau 10 epoch, Perceptron vẫn sai cả 4 mẫu ở mỗi lượt duyệt, và dự đoán cuối cùng chỉ đúng 2/4 mẫu. Có tăng lên 1.000 epoch cũng vậy.

### 5.2. Vì sao XOR không học được?

**XOR** (hoặc loại trừ) ra 1 khi **đúng một** trong hai đầu vào bằng 1.

```text
  x₂ ▲
   1 ┤  ■(0,1)        ●(1,1)       ■ = lớp 1
     │                             ● = lớp 0
     │       Thử kẻ MỘT đường thẳng
     │       tách ■ khỏi ●?
   0 ┤  ●(0,0)        ■(1,0)
     └──┬──────────────┬──────► x₁
        0              1
```

Hai điểm ■ nằm ở **hai góc chéo**, hai điểm ● nằm ở **hai góc chéo còn lại**. Không có đường thẳng nào để cả hai ■ ở một bên và cả hai ● ở bên kia. Thử vẽ ra giấy: đường nào cũng để lọt ít nhất một điểm sang nhầm phía.

Perceptron chỉ vẽ được **một đường thẳng**, nên nó thua. Đây là bài toán **không tách được tuyến tính** (not linearly separable).

> Trong thực tế, rất nhiều bài toán giống XOR: "Khách hàng **trẻ và thu nhập thấp** thì rủi ro, **già và thu nhập cao** cũng rủi ro (vay quá lớn), còn lại an toàn". Hai đặc trưng **kết hợp** với nhau mới quyết định kết quả. Một đường thẳng không mô tả được điều đó.

---

## 6. Perceptron trên dữ liệu thật: chẩn đoán ung thư vú

Dữ liệu ung thư vú (bài 2.12, 2.15): 569 mẫu, 30 chỉ số tế bào, nhãn 1 = lành tính, 0 = ác tính.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

du_lieu = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(du_lieu.data, du_lieu.target, test_size=0.2,
                                      random_state=42, stratify=du_lieu.target)
sc = StandardScaler().fit(Xtr)                    # chuẩn hóa: fit trên train (bài 1.11)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

p = Perceptron(n_epochs=20).fit(Xtr_s, ytr)
print("Số lỗi mỗi epoch:", p.so_loi)
print("Accuracy test (Perceptron):", round((p.predict(Xte_s) == yte).mean(), 3))

lg = LogisticRegression().fit(Xtr_s, ytr)
print("Accuracy test (Logistic):  ", round(lg.score(Xte_s, yte), 3))
```

**Kết quả mẫu:**

```text
Số lỗi mỗi epoch: [25, 15, 20, 10, 13, 9, 13, 16, 10, 12, 10, 8, 11, 11, 12, 9, 11, 16, 8, 10]
Accuracy test (Perceptron): 0.965
Accuracy test (Logistic):   0.982
```

**Đọc kết quả:**
- Với 30 chiều, Perceptron vẫn đạt 96,5%: dữ liệu này **gần như** tách được bằng một "mặt phẳng".
- Số lỗi mỗi epoch **nhảy lên xuống**, không về 0: vẫn còn vài mẫu nằm lẫn sang phía bên kia, nên Perceptron cứ chỉnh qua chỉnh lại. Trọng số cuối cùng phụ thuộc vào việc dừng ở epoch nào.
- Logistic Regression ổn định và tốt hơn một chút, vì nó tối ưu một loss mượt (Log Loss) thay vì chỉ sửa từng lỗi. Bài 3.2–3.5 sẽ đi theo hướng này: **hàm kích hoạt mượt + loss + gradient**.

> Scikit-learn cũng có sẵn `sklearn.linear_model.Perceptron`. Bạn có thể dùng để so sánh, nhưng trong thực tế gần như không ai dùng Perceptron một mình nữa. Giá trị của nó là **ý tưởng**: viên gạch của mọi mạng nơ-ron.

---

## 7. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Quên bias | Đường ranh giới luôn đi qua gốc tọa độ, không học được cả AND | Luôn có `b`, cập nhật `b` giống như một trọng số có đầu vào luôn bằng 1 |
| Không chuẩn hóa dữ liệu thật | Số lỗi dao động rất mạnh, accuracy thấp | Dùng `StandardScaler` như bài 1.11 |
| Nghĩ Perceptron cho ra xác suất | Đầu ra chỉ có 0 và 1 | Cần xác suất thì dùng sigmoid (Logistic, bài 2.4; mạng nơ-ron, bài 3.2) |
| Tăng epoch để "cứu" XOR | Số lỗi không bao giờ về 0 | Vấn đề nằm ở **kiến trúc** (một đường thẳng), không phải ở thời gian học |
| Viết `np.where(z > 0, ...)` thay vì `>=` | Kết quả tính tay lệch với code ở các mẫu có z = 0 | Thống nhất một quy ước và giữ nguyên |

---

## 8. Ứng dụng trong thực tế

- **Lịch sử:** máy Mark I Perceptron (1958) học phân biệt các hình đơn giản từ ảnh 20×20 điểm.
- **Ngày nay:** mỗi "nơ-ron" trong ChatGPT, trong mô hình nhận diện khuôn mặt, đều có dạng `z = w·x + b` rồi qua một hàm kích hoạt. Khác biệt là có hàng tỷ nơ-ron, xếp thành nhiều lớp, và hàm kích hoạt mượt hơn.
- **Hệ thống luật đơn giản:** cảnh báo nhiệt độ lò hơi, "điểm tín dụng" dạng cộng điểm (mỗi tiêu chí một trọng số, vượt ngưỡng thì duyệt) có cùng cấu trúc với một Perceptron.

---

## 9. Tóm tắt

1. Nơ-ron nhân tạo: `z = w·x + b`, rồi qua một hàm để ra quyết định.
2. Perceptron dùng hàm bậc thang: z ≥ 0 → 1, ngược lại 0.
3. Trọng số = độ quan trọng của từng đầu vào. Bias = độ "khó tính".
4. Quy tắc học: sai thì `w ← w + η·(y − ŷ)·x`.
5. Ranh giới quyết định là một đường thẳng (hoặc mặt phẳng khi nhiều chiều).
6. Dữ liệu tách được tuyến tính → Perceptron chắc chắn học được. XOR → không bao giờ.
7. Lời giải: **nhiều nơ-ron, nhiều lớp** (bài 3.2).

```text
                   Perceptron
                       │
     ┌─────────────────┼───────────────────┐
  Tính toán         Học                 Giới hạn
  z = w·x + b       sai thì nhích w     chỉ vẽ 1 đường thẳng
  bậc thang 0/1     dừng khi hết lỗi    → không học được XOR
                                         → cần MLP (bài 3.2)
```

---

## 10. Bài tập

1. **Tính tay** đầu ra của Perceptron có w = [1, −2], b = 0,5 cho các mẫu [1, 0], [0, 1], [1, 1].
2. Không dùng code, hãy **chọn tay** w và b để Perceptron thực hiện cổng **NAND** (ra 0 chỉ khi cả hai đầu vào bằng 1, còn lại ra 1).
3. Chạy class `Perceptron` ở mục 5 cho cổng AND với `lr=0.5` và `lr=2`. So sánh `so_loi` và trọng số cuối cùng với `lr=1`. Bạn rút ra điều gì?
4. **Thử thách:** dữ liệu `make_moons` (hai hình trăng lồng nhau) của Scikit-learn. Huấn luyện Perceptron 30 epoch và in accuracy. Vẽ hai lớp bằng `plt.scatter` và giải thích vì sao Perceptron không thể đạt 100%.

```python
from sklearn.datasets import make_moons
X, y = make_moons(n_samples=200, noise=0.1, random_state=0)
# TODO: huấn luyện Perceptron, in accuracy, vẽ dữ liệu
```

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. [1, 0]: z = 1 + 0,5 = 1,5 → **1**. [0, 1]: z = −2 + 0,5 = −1,5 → **0**. [1, 1]: z = 1 − 2 + 0,5 = −0,5 → **0**.
2. NAND là "đảo ngược" của AND. Thử lấy bộ trọng số AND (w = [2, 1], b = −3) rồi **đổi dấu tất cả**: w = [−2, −1], b = 3. Kiểm tra mẫu [1, 1]: z = −3 + 3 = 0, theo quy ước `z ≥ 0 → 1` sẽ ra **1**, sai! Phải lùi ngưỡng một chút: **b = 2,5**. Khi đó [0, 0] → 2,5 → 1; [0, 1] → 1,5 → 1; [1, 0] → 0,5 → 1; [1, 1] → −0,5 → 0. ✓ (Còn nhiều đáp án đúng khác, ví dụ w = [−1, −1], b = 1,5.)
3. Với trọng số khởi tạo bằng 0, `so_loi` **giống hệt nhau** ở cả ba giá trị lr. Trọng số cuối chỉ bị **nhân lên** theo lr: lr = 0,5 → w = [1; 0,5], b = −1,5; lr = 2 → w = [4, 2], b = −6. Lý do: mọi lần cập nhật đều là "± lr × x", nên toàn bộ w và b tỉ lệ với lr, và dấu của z không đổi. Với Perceptron khởi tạo 0, **learning rate không ảnh hưởng đến kết quả phân loại**. Điều này sẽ khác hẳn với mạng nơ-ron (bài 3.5).
   (Lưu ý: nếu dùng lr = 0,1, các phép cộng số thập phân có thể làm z ra 1e-17 thay vì đúng 0, khiến kết quả lệch một chút. Đây là lý do mục 4.2 chọn η = 1.)
4. Code:
```python
import matplotlib.pyplot as plt
p = Perceptron(n_epochs=30).fit(X, y)
print(round((p.predict(X) == y).mean(), 3))      # 0.84 (thử 31 epoch: 0.875, dao động theo epoch dừng)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm")
plt.show()
```
   Hai mặt trăng **cong và lồng vào nhau**: phần "mũi" của trăng này thò vào lòng trăng kia. Một đường thẳng bất kỳ luôn cắt nhầm một phần mũi trăng. Cần một **đường cong**, tức là cần mạng nhiều lớp (bài 3.2 sẽ giải bài này).

---

## 11. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Một nơ-ron nhân tạo tính gì? | z = w·x + b, rồi đưa z qua một hàm để ra quyết định. |
| Perceptron dùng hàm gì ở bước cuối? | Hàm bậc thang: z ≥ 0 → 1, ngược lại 0. |
| Bias có tác dụng gì? | Dịch ngưỡng: quyết định nơ-ron dễ hay khó "bật". |
| Quy tắc học của Perceptron? | w ← w + η·(y − ŷ)·x; b ← b + η·(y − ŷ). |
| Khi nào Perceptron chắc chắn học xong? | Khi dữ liệu tách được bằng một đường thẳng (mặt phẳng). |
| Vì sao Perceptron không học được XOR? | Hai lớp nằm ở hai cặp góc chéo, không đường thẳng nào tách được. |
| Perceptron khác Logistic Regression ở đâu? | Perceptron ra 0/1 bằng bậc thang; Logistic ra xác suất bằng sigmoid. |
| Ranh giới quyết định của Perceptron 2 đầu vào có hình gì? | Một đường thẳng w₁x₁ + w₂x₂ + b = 0. |
| Ai chỉ ra giới hạn XOR, năm nào? | Minsky và Papert, sách *Perceptrons* (1969). |
| Cách vượt qua giới hạn của Perceptron? | Ghép nhiều nơ-ron thành nhiều lớp (MLP) với hàm kích hoạt phi tuyến. |

**Bài tiếp theo:** 3.2 – MLP & Activation Function: ghép nhiều nơ-ron để giải XOR.
