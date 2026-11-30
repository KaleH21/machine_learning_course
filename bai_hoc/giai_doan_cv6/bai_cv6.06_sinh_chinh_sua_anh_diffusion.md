# Bài CV6.6 – Sinh và chỉnh sửa ảnh bằng diffusion

> **CV6 · 2 buổi** · Buổi 1 tính thêm và khử nhiễu. Buổi 2 thử text-to-image, image-to-image và chấm đầu ra.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Mô tả nhiễu thuận và khử nhiễu theo bước.
- Tính mức nhiễu và ước lượng tín hiệu sạch trên ví dụ nhỏ.
- Dùng prompt và ảnh đầu vào để sinh, chỉnh sửa rồi phân tích lỗi có hệ thống.

## Ôn nhanh kiến thức cần có

Ôn phân phối và seed ở 1.10, MSE ở 2.3, mạng dự đoán ở 3.5, mã hóa ảnh–chữ ở CV6.3.

## Mở đầu

Bạn muốn tạo bản phác thảo chậu cây màu xanh và chuyển một ảnh quả cam thành minh họa. Ảnh đầu ra có thể rất đẹp nhưng sai số lượng, đổi vị trí vật hoặc làm mất chữ trên nhãn.

## Trực giác

Tưởng tượng một bức ảnh bị phủ sương theo từng lượt. Máy học từ nhiều ảnh để đoán cấu trúc có thể nằm phía sau. Hướng dẫn bằng chữ làm một số cấu trúc hợp lý hơn, còn ảnh gợi ý giúp giữ bố cục ban đầu.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Forward diffusion | Quá trình thêm nhiễu | Biến dữ liệu sạch thành mẫu nhiễu dần theo lịch. | Thêm nhiễu Gaussian vào ảnh ở bước t. |
| Denoising | Khử nhiễu | Ước lượng thành phần sạch hoặc nhiễu từ dữ liệu nhiễu. | Dự đoán nhiễu trong latent. |
| Noise schedule | Lịch nhiễu | Quy định cường độ nhiễu theo bước. | Bước sau giữ ít tín hiệu hơn. |
| Conditioning | Điều kiện hóa | Cấp tín hiệu giúp điều khiển kết quả. | Dùng embedding prompt và ảnh gốc. |
| Latent | Biểu diễn ẩn | Tensor nén để xử lý thay cho pixel ở một số hệ. | Stable Diffusion khử nhiễu latent rồi giải mã ảnh. |
| Inpainting | Điền hoặc sửa theo mặt nạ | Đưa mask để chỉ vùng cần chỉnh. | Sửa nền phía sau chậu. |

### Thêm nhiễu và học khử nhiễu

Một biểu thức trong DDPM là $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$. $x_0$ là tín hiệu sạch đã chuẩn hóa, $x_t$ là tín hiệu ở bước t, $\epsilon$ là nhiễu chuẩn và $\bar\alpha_t\in[0,1]$ là hệ số giữ tín hiệu tích lũy. Các số dùng thang chuẩn hóa trong ví dụ. Nếu $x_0=1$, $\bar\alpha_t=0,64$ và $\epsilon=-0,5$ thì $x_t=0,8-0,3=0,5$. Khi học, mô hình có thể dự đoán nhiễu rồi chấm MSE so với nhiễu đã sinh. Một số hệ dự đoán tín hiệu sạch hoặc tham số hóa khác. Khi sinh, bắt đầu từ nhiễu rồi lặp mạng và scheduler theo cấu hình checkpoint. [DDPM](https://arxiv.org/abs/2006.11239)

Ví dụ rời rạc giả sử tín hiệu sạch chỉ là ±1. Với xác suất trước bằng nhau, lấy tỷ số likelihood Gaussian để tính khả năng ±1 cho cùng giá trị nhiễu. Ở $x_t=0,3$, $\bar\alpha=0,64$, hai tâm phân phối là ±0,8 và phương sai 0,36. Log tỷ số dương so âm là $2\times0,8\times0,3/0,36\approx1,333$. Sigmoid cho xác suất dương xấp xỉ 0,7914 và xác suất âm xấp xỉ 0,2086. Trung bình hậu nghiệm gần $1\times0,7914-1\times0,2086=0,5828$. Đây là bộ khử nhiễu giải tích trên hai giá trị. Khi sinh ảnh, mạng học một bài toán nhiều chiều phức tạp hơn.

### Chỉnh sửa và đánh giá

Text-to-image lấy điều kiện chữ và một latent nhiễu. Image-to-image thêm nhiễu vào biểu diễn của ảnh gốc trước khi khử nhiễu theo prompt. Với pipeline phù hợp, strength cao hơn thường cho phép đổi mạnh hơn, cần kiểm tra cùng prompt và seed. Inpainting nhận thêm mask để định vùng sửa. Đo riêng việc đúng prompt, bảo toàn chi tiết cần giữ, và lỗi cấu trúc như thừa vật hoặc nhãn chữ sai. Ảnh sinh có thể trông thật dù chứa chi tiết không có trong ảnh nguồn. Nên ghi checkpoint, seed, cách tạo ảnh để truy nguồn. [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo)

## Thực hành Colab

### Ô 1 – Tính một bước thêm nhiễu

Python chuẩn. Tự đặt nhiễu để đối chiếu bằng tay.

```python
from math import exp, log, sqrt


def add_noise(clean, noise, alpha_bar):
    return sqrt(alpha_bar) * clean + sqrt(1 - alpha_bar) * noise


print(round(add_noise(1, -0.5, 0.64), 3))
```

```text
0.5
```

### Ô 2 – Khử nhiễu giải tích từ hai giá trị sạch

Sau ô 1. So cùng quan sát với hai phân bố trước. Xác suất trước ở đây là điều kiện mô phỏng.

```python
def denoise(observed, alpha_bar, prior_positive):
    likelihood_ratio = 2 * sqrt(alpha_bar) * observed / (1 - alpha_bar)
    prior_ratio = log(prior_positive / (1 - prior_positive))
    posterior = 1 / (1 + exp(-(likelihood_ratio + prior_ratio)))
    return posterior, 2 * posterior - 1


for prior in (0.5, 0.25):
    p, clean_estimate = denoise(0.3, 0.64, prior)
    print(prior, round(p, 3), round(clean_estimate, 3))
```

```text
0.5 0.791 0.583
0.25 0.558 0.117
```

### Ô 3 – Cài pipeline sinh ảnh

GPU Colab chạy nhanh hơn. Pipeline tải trọng số SD-Turbo fp16 ở lần đầu rồi dùng float32 khi chạy trên CPU. Nếu chỉ học phần toán, dùng hai ô trên.

```python
%pip install -q diffusers==0.32.2 transformers==4.49.0 accelerate safetensors
```

### Ô 4 – Sinh ảnh từ prompt

Sau ô 3. Checkpoint SD-Turbo bản fp16. Seed 63. Câu mô tả có số lượng chậu và vị trí để dễ chấm. Kích thước ảnh dự kiến 512 × 512.

```python
import torch
from IPython.display import display
from diffusers import AutoPipelineForText2Image

device = "cuda" if torch.cuda.is_available() else "cpu"
precision = torch.float16 if device == "cuda" else torch.float32
pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sd-turbo", torch_dtype=precision, variant="fp16"
).to(device)
prompt = "Two small blue flower pots side by side on a white table"
generated = pipe(prompt=prompt, num_inference_steps=1, guidance_scale=0.0,
                 generator=torch.Generator(device=device).manual_seed(63))
picture = generated.images[0]
print(picture.size)
display(picture)
```

```text
(512, 512)
```

### Ô 5 – Chỉnh ảnh gốc với hai mức strength

Sau ô 4. Dùng ảnh quả cam thật từ OpenCV. Giữ prompt, ảnh và seed. Số bước cấu hình là 4 để hai mức đều có ít nhất một bước thực hiện. Kết quả chi tiết phụ thuộc GPU và scheduler. [Ảnh orange.jpg](https://github.com/opencv/opencv/blob/4.x/samples/data/orange.jpg)

```python
from io import BytesIO
from urllib.request import urlopen

from PIL import Image
from diffusers import AutoPipelineForImage2Image

base = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
with urlopen(base + "orange.jpg", timeout=30) as response:
    source = Image.open(BytesIO(response.read())).convert("RGB")
source = source.resize((512, 512), Image.Resampling.LANCZOS)
editor = AutoPipelineForImage2Image.from_pipe(pipe)
display(source)
for strength in (0.25, 0.75):
    result = editor(
        prompt="watercolor illustration of an orange fruit on white",
        image=source, strength=strength, num_inference_steps=4,
        guidance_scale=0.0,
        generator=torch.Generator(device=device).manual_seed(63),
    ).images[0]
    print(strength, result.size)
    display(result)
```

```text
0.25 (512, 512)
0.75 (512, 512)
```

Ở lần chạy CPU với seed 63, ô 4 tạo đúng hai chậu xanh đặt cạnh nhau. Ở ô 5, strength 0,25 giữ phần lớn ảnh cam gốc. Với 0,75, ảnh có nét minh họa rõ hơn, thêm lá ở đỉnh quả và vẫn giữ nền xanh dù prompt yêu cầu nền trắng. Khi chấm, ghi riêng trường hợp thêm chi tiết và trường hợp bỏ sót yêu cầu về nền.

## Lỗi thường gặp

- Chọn strength và số bước có tích nhỏ hơn 1 với SD-Turbo. Dùng cấu hình đủ số bước thực.
- So ảnh của hai prompt nhưng thay seed. Giữ seed khi cô lập tác động prompt.
- Đánh giá chỉ bằng đẹp/xấu. Ghi số vật, màu, bố cục và phần cần giữ để chấm.

## Ứng dụng thực tế

- Phác thảo phối màu để duyệt thiết kế.
- Chỉnh nền ảnh minh họa trong khi kiểm tra các chi tiết sản phẩm phải giữ.

## Tóm tắt

- Diffusion thêm nhiễu theo lịch và học đảo quá trình.
- Có thể điều kiện hóa bằng chữ, ảnh hoặc mask.
- Kiểm tra xem ảnh sinh đáp ứng từng ràng buộc và giữ chi tiết nào.

```text
Ảnh sạch → lịch nhiễu → mẫu nhiễu
Nhiễu hoặc ảnh gốc → khử nhiễu + điều kiện → ảnh → kiểm tra
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Forward diffusion làm gì?

- A. Thêm nhiễu
- B. Tạo bbox
- C. Chọn lớp
- D. Đổi tệp HTML

**Câu 2.** Conditioning có thể dùng gì?

- A. Chỉ FPS
- B. Prompt hoặc ảnh gợi ý
- C. Chỉ số file
- D. Tên thư mục

**Câu 3.** Inpainting cần thêm gì để chỉ vùng?

- A. Seed khác
- B. K cố định
- C. Mặt nạ
- D. Bbox camera bắt buộc

**Câu 4.** Latent trong Stable Diffusion là gì?

- A. Nhãn phân lớp
- B. File kết quả
- C. Chỉ prompt
- D. Biểu diễn ẩn

### Vận dụng

**Câu 5.** x₀=1, ᾱ=0,64, ε=−0,5. x_t?

- A. 0,5
- B. 0,8
- C. 1,1
- D. 0,14

**Câu 6.** P(dương)=0,8 và tín hiệu ±1. Trung bình hậu nghiệm?

- A. 0,8
- B. 0,6
- C. 0,2
- D. 1

**Câu 7.** 4 bước, strength 0,25. Có bao nhiêu bước img2img theo tài liệu SD-Turbo?

- A. 0
- B. 4
- C. 1
- D. 16

**Câu 8.** Muốn khảo sát riêng strength, giữ gì?

- A. Chỉ kích thước
- B. Đổi cả prompt
- C. Đổi seed mỗi lượt
- D. Prompt, seed, ảnh và checkpoint

### Phân tích

**Câu 9.** Ảnh sinh trông thật và có chữ rõ. Có thể dùng làm bằng chứng gốc không?

- A. Cần nguồn độc lập
- B. Luôn được
- C. Chỉ cần độ phân giải cao
- D. Có nếu prompt ngắn

**Câu 10.** Muốn thay nền và giữ vùng vật tốt hơn, thử gì?

- A. Tăng seed
- B. Dùng inpainting với mask nền và kiểm tra vùng giữ
- C. Thay mọi lớp
- D. Chỉ đo FPS

## Bài tập thực hành

### Bài 1 – Cơ bản

Thay nhiễu bằng +0,5 ở ô 1. Tính x_t.

```python
noise = 0.5
# TODO: gọi add_noise với cùng alpha_bar
```

### Bài 2 – Trung bình

Dùng quả cam thật từ ảnh mẫu OpenCV, chạy hai mức strength và chấm ba thuộc tính đã chọn trước. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

```python
criteria = ["giữ số quả", "giữ bố cục", "đúng phong cách"]
# TODO: chấm theo từng strength và lưu kết quả
```

### Bài 3 – Thử thách

Thiết kế phép thử sinh ảnh có ràng buộc vị trí và số lượng. Tiêu chí gồm ít nhất ba seed, hai khuôn prompt, quy tắc chấm minh bạch và kết quả lỗi.

```python
seeds = (17, 35, 63)
# TODO: tạo bảng điểm từng ràng buộc trên từng ảnh
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| ᾱ mô tả gì? | Lượng tín hiệu giữ lại theo lịch. |
| Nhiễu thuận thường dùng loại nào? | Gaussian. |
| Img2img thêm thông tin gì? | Ảnh gốc để khởi tạo. |
| Mask hỗ trợ việc gì? | Xác định vùng cần chỉnh. |
| Khi so prompt nên giữ gì? | Checkpoint, seed và các tham số khác. |

## Đọc thêm và câu hỏi chuyển bài

Một mô hình có sẵn chạy tốt trên ảnh thông thường nhưng giảm điểm ở miền khác. Ta thích nghi với ít nhãn ra sao? [Thích nghi mô hình với miền đích](bai_cv6.07_thich_nghi_mien_dich.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Quá trình thuận làm tín hiệu thành nhiễu. B, C, D khác tác vụ.
2. **B**. Chữ và ảnh có thể điều khiển sinh. A, C, D không phải điều kiện nêu trong bài.
3. **C**. Mask chọn pixel cần chỉnh. A, B, D không đặc tả vùng theo cách này.
4. **D**. Latent là tensor nén. A, B, C khác dữ liệu.
5. **A**. 0,8+0,6×(−0,5)=0,5. B bỏ nhiễu, C đổi dấu, D dùng nhầm hệ số.
6. **B**. 0,8−0,2=0,6. A và C là xác suất từng phía, D bỏ phía âm.
7. **C**. 4×0,25=1. A không đủ, B bỏ strength, D chia sai.
8. **D**. D cô lập tham số cần thử. A thiếu điều kiện và B, C làm lẫn biến.
9. **A**. Độ thật thị giác không xác nhận sự kiện. B, C, D không cung cấp nguồn.
10. **B**. Mask đặt vùng sửa. A, C, D không giải quyết yêu cầu bảo toàn.

### Lời giải thực hành

#### Bài 1 – Cơ bản

0,8+0,3=1,1 trên thang tín hiệu chưa cắt.

```python
assert abs(add_noise(1, noise, 0.64) - 1.1) < 1e-9
```

#### Bài 2 – Trung bình

Đề xuất bảng nhị phân mỗi thuộc tính và ảnh. Chấm bằng mắt với cùng ảnh nguồn. Mức mạnh hơn có thể đổi được phong cách rõ hơn nhưng làm lệch bố cục.

#### Bài 3 – Thử thách

Trong mỗi seed dùng cùng ảnh đầu vào hoặc cùng kích thước cho hai prompt. Báo tỷ lệ đúng số lượng, đúng vị trí và đúng cả hai. Đưa ca khó đã sinh kèm seed.
