# Bài CV7.5 – Đóng gói mô hình và kiểm tra tương đương

> **CV7 · 2 buổi** · Buổi 1 chốt hợp đồng ảnh, tọa độ và xuất ONNX. Buổi 2 chạy kiểm tra tương đương và thử lỗi tiền xử lý.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Ghi rõ dtype, thứ tự màu, shape và phép chuẩn hóa ở đầu vào.
- Xuất một đầu dự đoán hộp sang ONNX và chạy bằng CPU provider.
- So kết quả thô và hộp ở lưới ảnh gốc với dung sai định trước.

## Ôn nhanh kiến thức cần có

CV1.1 đọc BGR/RGB, CV1.5 biến đổi lưới, CV3.1 đọc hộp, CV5.1 đổi hệ tọa độ. Bài này nối phần đóng gói C.1.

## Mở đầu

Sau khi xuất mô hình, điểm dự đoán trên một tensor kiểm thử khớp. Nhưng hộp trên video thật lệch xuống dưới vì phần mềm quên trừ padding. Muốn bắt lỗi đó, phải thử cả đường đi từ ảnh gốc đến kết quả.

## Trực giác

Chuyển một bản đồ có viền sang khung mới đòi nhớ tỉ lệ và độ dày viền. Nếu hai người nhận cùng con số trên bản đồ nhưng một người đếm từ mép viền, hai dấu đánh sẽ rơi ở hai nơi.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| ONNX | Định dạng mô hình trao đổi | Lưu đồ thị suy luận và trọng số. | Xuất đầu dự đoán tọa độ. |
| Execution provider | Bộ thực thi | Backend chạy các phép toán. | CPUExecutionProvider. |
| Letterbox | Đệm giữ tỉ lệ | Resize rồi thêm viền tới cỡ chuẩn. | 80 × 40 về 64 × 32 rồi đệm trên/dưới 16. |
| Parity check | Kiểm tra tương đương | So đầu ra trước và sau xuất trên cùng bộ mẫu. | So tọa độ trước/sau trong dung sai. |
| Golden sample | Mẫu đối chiếu cố định | Trường hợp đã chốt đầu vào và đầu ra tham chiếu. | Ảnh dọc và ảnh ngang có vật gần biên. |

### Hợp đồng đầu cuối

Chốt nguồn ảnh BGR uint8, đổi RGB, resize/đệm, thang [0,1], dtype float32 và cách bóc tensor. Lưu kích thước model và phép đổi tọa độ của từng ảnh. Bài xuất một đầu hồi quy đơn giản nhận đặc trưng hình dạng của vùng đỏ trong ảnh mô phỏng. Ảnh trung gian có dạng HWC, graph nhận [N,4] đặc trưng float32. Với detector khác, phải khóa tên đầu ra, định dạng hộp, mức điểm và thứ tự NMS. [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html) · [sklearn-onnx](https://onnx.ai/sklearn-onnx/)

Tọa độ chuyển vào lưới model dùng $u'=s_xu+p_x$, $v'=s_yv+p_y$. $u,v$ là pixel gốc theo biên ảnh, $s_x,s_y$ là hệ số từ kích thước đã làm tròn, $p_x,p_y$ là padding tính theo pixel. Ảnh 80 × 40 thành 64 × 32 có s=0,8, padding trái 0 và trên 16. Pixel (20,10) thành (16,24). Đổi ngược trừ padding rồi chia tỉ lệ. Nếu quên trừ padding trên, v thành 30 thay vì 10. Kiểm tra cả vị trí góc và gần mép. Dung sai ví dụ là 0,001 px ở lưới gốc. Với INT8 hoặc provider khác, đặt ngưỡng trước và chấm thêm metric tác vụ, vì parity FP32 không chứng minh chất lượng sau lượng tử hóa.

## Thực hành Colab

### Ô 1 – Đổi tọa độ không dùng thư viện

Tự đặt số theo ví dụ tính tay. Lưu thứ tự metadata là scale ngang, scale dọc, pad trái, pad trên.

```python
def restore(box, params):
    sx, sy, left, top = params
    x1, y1, x2, y2 = box
    return ((x1 - left) / sx, (y1 - top) / sy,
            (x2 - left) / sx, (y2 - top) / sy)


print(restore((16, 24, 40, 40), (0.8, 0.8, 0, 16)))
```

```text
(20.0, 10.0, 50.0, 30.0)
```

### Ô 2 – Cài các gói xuất và chạy ONNX

Chạy ô riêng trên Colab. Các ô còn dùng OpenCV, NumPy và scikit-learn có sẵn.

```python
%pip install -q onnx==1.20.1 onnxruntime==1.23.2 skl2onnx==1.19.1
```

### Ô 3 – Tạo ảnh, tiền xử lý và fit đầu hồi quy

Chạy sau ô 2. Vật đỏ trên nền đen, kích thước và vị trí thay đổi theo seed 75. Đặc trưng gồm tâm và độ lệch chuẩn vị trí các pixel đỏ trên lưới 64.

```python
import cv2 as cv
import numpy as np
from sklearn.linear_model import LinearRegression


def prepare(image):
    h, w = image.shape[:2]
    size = 64
    ratio = size / max(h, w)
    nw, nh = round(w * ratio), round(h * ratio)
    left, top = (size - nw) // 2, (size - nh) // 2
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[top:top+nh, left:left+nw] = cv.resize(rgb, (nw, nh))
    return canvas.astype(np.float32) / 255, (nw / w, nh / h, left, top)


def describe(rgb):
    red = (rgb[:, :, 0] > 0.7) & (rgb[:, :, 2] < 0.25)
    y, x = np.nonzero(red)
    if not len(x):
        raise ValueError("Thiếu vùng đỏ trong dữ liệu mẫu")
    return np.float32([x.mean()+0.5, y.mean()+0.5, x.std(), y.std()])


def make_cases(count, seed):
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(count):
        w, h = (120, 60) if i % 2 else (60, 120)
        left, top = rng.integers(5, 19, 2)
        bw, bh = rng.integers(12, 32, 2)
        box = (left, top, left+bw, top+bh)
        image = np.zeros((h, w, 3), np.uint8)
        image[top:top+bh, left:left+bw, 2] = 255
        rgb, params = prepare(image)
        sx, sy, dx, dy = params
        target = (box[0]*sx+dx, box[1]*sy+dy,
                  box[2]*sx+dx, box[3]*sy+dy)
        cases.append((image, describe(rgb), params, target))
    return cases


train = make_cases(80, 75)
x = np.stack([case[1] for case in train])
y = np.float32([case[3] for case in train])
model = LinearRegression().fit(x, y)
print(x.shape, y.shape)
```

```text
(80, 4) (80, 4)
```

### Ô 4 – Xuất, chạy và kiểm tra hộp sau đổi hệ

Sau ô 1–3. Dùng 12 ảnh mới seed 76, cả ảnh ngang và dọc. Chạy provider CPU và dùng lại đúng tiền xử lý. Kiểm thêm trực tiếp bộ tiền xử lý trên các ảnh gốc.

```python
import onnx
import onnxruntime as ort
from skl2onnx import to_onnx

# Ảnh đối chiếu có vị trí và màu biết trước, độc lập với make_cases.
fixture = np.zeros((32, 64, 3), dtype=np.uint8)
fixture[8:16, 10:14, 2] = 255
fixture_rgb, transform = prepare(fixture)
assert fixture_rgb.dtype == np.float32
assert fixture_rgb.shape == (64, 64, 3)
assert tuple(fixture_rgb[24, 10]) == (1., 0., 0.)
assert restore((10, 24, 14, 32), transform) == (10, 8, 14, 16)

bundle = to_onnx(model, x[:1], target_opset=17)
onnx.checker.check_model(bundle)
onnx.save_model(bundle, "box_head_cv7.onnx")

options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(
    "box_head_cv7.onnx", options, providers=["CPUExecutionProvider"]
)
name = session.get_inputs()[0].name
cases = make_cases(12, 76)
features = []
for image, expected, _, _ in cases:
    rgb, _ = prepare(image)
    value = describe(rgb)
    np.testing.assert_array_equal(value, expected)
    features.append(value)

matrix = np.stack(features)
before = model.predict(matrix)
after = session.run(None, {name: matrix})[0]
np.testing.assert_allclose(after, before, rtol=0, atol=0.001)
expected = np.array([restore(box, case[2])
                     for box, case in zip(before, cases)])
actual = np.array([restore(box, case[2])
                   for box, case in zip(after, cases)])
np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)
print("hộp", len(actual), "sai lệch tối đa (px)",
      f"{np.abs(actual - expected).max():.6f}")
```

```text
hộp 12 sai lệch tối đa (px) 0.000000
```

Kết quả mẫu CPU với ONNX Runtime 1.23.2. Mép vùng đỏ được dùng kiểm tiền xử lý và phép đổi hệ. Điểm parity chỉ so hai runtime trên cùng bộ mẫu.

## Lỗi thường gặp

- Kiểm chỉ tensor đầu ra và bỏ tọa độ ảnh gốc. Thêm ảnh khác tỉ lệ để thử cả đổi hệ.
- Đổi BGR thành RGB sai lúc hoặc chia 255 hai lần. Kiểm dtype, màu đỏ/xanh và giá trị pixel mẫu.
- Sai khác quá dung sai bị làm tròn trước khi so. So số thực và log sai khác lớn nhất.

## Ứng dụng thực tế

- Nghiệm thu mô hình phát hiện trên máy CPU của dây chuyền.
- Kiểm tra preprocessing khi chuyển máy chủ phân loại ảnh sang runtime khác.

## Tóm tắt

- Đóng gói graph cùng hợp đồng đầu vào và đầu ra.
- Chấm parity ở lưới model và ở hệ tọa độ gốc.
- Đổi provider hoặc lượng tử hóa cần chấm metric tác vụ lần nữa.

```text
Ảnh gốc → preprocess và metadata → đầu hồi quy → hộp model → hộp gốc
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Letterbox là gì?

- A. Resize giữ tỉ lệ và đệm
- B. Đổi mọi ảnh thành xám
- C. Gộp nhãn
- D. Tính p95

**Câu 2.** Provider thực hiện gì?

- A. Gán nhãn
- B. Chạy graph
- C. Chia tập test
- D. Đổi tên ảnh

**Câu 3.** Parity so gì?

- A. Chỉ tên tệp
- B. Chỉ model size
- C. Kết quả trước/sau trên cùng đầu vào
- D. Tần suất video

**Câu 4.** Dung sai nên chốt lúc nào?

- A. Sau khi thấy lỗi lớn
- B. Thay từng ảnh
- C. Theo tên tệp
- D. Trước khi chạy nghiệm thu

### Vận dụng

**Câu 5.** Scale 0,8 và không đệm x, u=20 vào model thành?

- A. 16
- B. 25
- C. 20
- D. 36

**Câu 6.** v'=24, pad trên 16, scale 0,8. v gốc?

- A. 30
- B. 10
- C. 5
- D. 24

**Câu 7.** Màu đỏ ở BGR có pixel (0,0,255). Sau RGB?

- A. (0,0,255)
- B. (0,255,0)
- C. (255,0,0)
- D. (255,255,0)

**Câu 8.** Sai khác 0,0001 px, dung sai 0,001 px, rtol=0. Kiểm thế nào?

- A. Không đạt
- B. Đổi nhãn
- C. Cần đo lại mọi pixel
- D. Đạt

### Phân tích

**Câu 9.** Tọa độ thô khớp nhưng ảnh hiển thị lệch. Bước nên đọc?

- A. Bỏ padding, tỉ lệ, clipping
- B. Chỉ seed
- C. Tăng số epoch
- D. Thêm một nhãn

**Câu 10.** Chạy GPU có kết quả sát CPU trên 3 ảnh. Có thể bỏ chấm tác vụ INT8 không?

- A. Bỏ luôn
- B. Cần kiểm riêng trên dữ liệu phù hợp
- C. Dùng ba ảnh làm test đầy đủ
- D. Chỉ cần thông lượng

## Bài tập thực hành

### Bài 1 – Cơ bản

Đổi pad trên từ 16 thành 10 và tính lại hộp gốc.

```python
params = (0.8, 0.8, 0, 10)
# TODO: khôi phục hộp model
```

### Bài 2 – Trung bình

Chọn vài ảnh thật từ OpenCV sample, chẳng hạn apple.jpg và fruits.jpg. Đo sai khác của hai bản tiền xử lý độc lập trên cùng ảnh và vẽ một hộp đánh dấu gốc trước/sau vòng biến đổi. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

```python
names = ('apple.jpg', 'fruits.jpg')
# TODO: so màu, kích thước, metadata và vòng tọa độ
```

### Bài 3 – Thử thách

Gây lỗi ở một bước rồi viết phép kiểm bắt đúng bước. Tiêu chí gồm ít nhất một lỗi màu và một lỗi hình học.

```python
faults = ('swap_channels', 'ignore_padding')
# TODO: chạy kiểm thử với cùng ảnh đối chiếu
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Provider CPU tên gì? | CPUExecutionProvider. |
| Vì sao lưu pad? | Đổi hộp về ảnh gốc. |
| Dung sai tuyệt đối liên quan gì? | Sai khác tối đa theo đơn vị đầu ra. |
| Mẫu kiểm nên có kiểu tỷ lệ nào? | Ít nhất ảnh ngang và ảnh dọc. |
| Chuyển INT8 cần đo thêm gì? | Chất lượng tác vụ trên tập giữ lại. |

## Đọc thêm và câu hỏi chuyển bài

Khi mô hình tương đương, xử lý từng frame có đáp ứng thời gian thực trên thiết bị đích không? [Đo độ trễ và xử lý video thực tế](bai_cv7.06_do_do_tre_xu_ly_video.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Letterbox giữ tỉ lệ trước đệm. B, C, D thuộc bước khác.
2. **B**. Provider thực thi phép toán. A, C, D không thuộc backend.
3. **C**. C là so tương đương. Các lựa chọn kia không đo đầu ra.
4. **D**. Chốt trước tránh thay quy tắc để qua kiểm tra. A, B, C không ổn định.
5. **A**. 0,8×20=16. B chia, C không đổi, D cộng nhầm.
6. **B**. (24−16)/0,8=10. A quên pad, C nhân sai, D giữ model.
7. **C**. Đảo B/R. A giữ BGR, B và D sai kênh.
8. **D**. Sai khác tuyệt đối nhỏ hơn dung sai. A sai bất đẳng thức, B và C không cần.
9. **A**. Lỗi xuất hiện ở phần đổi từ model sang ảnh. B, C, D không trực tiếp kiểm biến đổi.
10. **B**. Backend và độ chính xác số có thể ảnh hưởng metric. A, C, D thiếu kiểm chất lượng.

### Lời giải thực hành

#### Bài 1 – Cơ bản

y₁ từ (24−10)/0,8 thành 17,5 px.

```python
assert restore((16, 24, 40, 40), params)[1] == 17.5
```

#### Bài 2 – Trung bình

Ảnh này dùng kiểm tra preprocessing, không phải test hồi quy vật đỏ. Chốt ảnh dọc và ngang, điểm gần mép, dung sai nội suy và thứ tự RGB.

#### Bài 3 – Thử thách

Màu đỏ qua sai BGR làm thiếu vùng đỏ. Bỏ padding có thể chỉ lộ ở ảnh không vuông. Kiểm riêng tensor màu và vòng tọa độ trước khi chạy graph.
