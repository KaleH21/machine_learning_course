# Bài CV1.9 – Miền tần số và phục hồi ảnh

## Sau bài này bạn có thể

- Xác định thành phần trung bình và cặp đỉnh của sọc trong phổ Fourier 2D.
- Đối chiếu một phép lọc tuyến tính trong miền ảnh với phép nhân trong miền tần số.
- Đo tác động của lọc lên nhiễu và độ nét bằng hai đại lượng riêng.
- Giải thích vì sao tăng nét và phục hồi từ ảnh mờ có giới hạn.

## Ôn nhanh

Ôn kernel ở CV1.2, gradient ở CV1.3 và họa tiết lặp ở CV1.8. Buổi 1 đọc phổ và đối chiếu hai cách lọc. Buổi 2 khử nhiễu và đo mức giữ biên.

## Tình huống thực tế

Máy quét tạo sọc đều trên ảnh một nhãn in. Làm mờ cả ảnh có thể giảm sọc nhưng cũng làm chữ khó đọc. Nếu tìm được dấu vết của sọc trong phổ, ta có thể thử giảm đúng thành phần gây lỗi.

## Trực giác

Một bản nhạc có thể được nghe theo thời gian hoặc mô tả bằng các nốt. Một ảnh cũng có thể xem dưới dạng các pixel, hoặc xem như nhiều lớp sóng sáng tối chồng lên nhau. Các sọc lặp đều tạo ra vài thành phần mạnh. Biên sắc và nhiễu ngẫu nhiên thường trải năng lượng trên nhiều thành phần.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa và ví dụ |
|---|---|
| Spatial domain (miền không gian) | Biểu diễn theo vị trí pixel. Một cạnh xuất hiện tại cột 64. |
| Spatial frequency (tần số không gian) | Mức lặp của sáng tối theo khoảng cách. Sọc chu kỳ 8 pixel có tần số 1/8 chu kỳ trên pixel. |
| Discrete Fourier Transform (biến đổi Fourier rời rạc) | Đổi ảnh lưới thành hệ số của sóng trên lưới. Một sóng cos lý tưởng cho hai hệ số đối xứng. |
| Magnitude (biên độ) và phase (pha) | Độ lớn hệ số và góc của nó. Dịch một họa tiết theo vòng giữ biên độ nhưng đổi pha. |
| Low-pass filter (lọc thông thấp) | Giữ biến thiên chậm. Lọc trung bình làm dịu nhiễu nhưng có thể làm mềm chữ. |
| Notch filter (lọc chặn dải hẹp) | Giảm thành phần gần một tần số mục tiêu. Ảnh nhiễu sọc đều phù hợp hơn nhiễu ngẫu nhiên. |
| Point spread function (hàm lan điểm) | Hình ảnh thu được từ một điểm sáng lý tưởng. Một ảnh bị rung có thể biến điểm thành vệt. |
| Deconvolution (giải tích chập) | Ước lượng ảnh trước khi bị làm mờ. Khi vệt lan điểm đã biết, phép nghịch đảo vẫn có thể khuếch đại nhiễu. |

### Hai tọa độ của phổ

Ảnh có `H` hàng, `W` cột. Chỉ số phổ `u` theo cột và `v` theo hàng tương ứng các tần số `u/W` và `v/H` chu kỳ/pixel, có tính chu kỳ theo kích thước lưới. Sóng `cos(2π*u*x/W)` thay đổi theo cột `x`, vì vậy nhìn thành sọc dọc. Với `W = 8` và `u = 2`, sóng lặp 2 vòng trên 8 pixel, mỗi chu kỳ dài 4 pixel. Sóng tăng giảm quanh 0 nên giá trị trung bình bằng 0.

Hệ số **DC (thành phần một chiều)** ở chỉ số `(0, 0)` trước khi gọi `fftshift` là tổng pixel theo quy ước mặc định của NumPy. Ảnh 2 × 2 toàn mức 10 có DC bằng 40, trung bình bằng `40/4 = 10` mức xám. Sau `fftshift`, DC nằm giữa hình phổ. `log1p(abs(F))` chỉ giúp hiển thị. Khi tái tạo phải dùng hệ số phức `F` để giữ pha.

### Lọc và đo chất lượng

Tích chập tuần hoàn của ảnh và kernel tương đương `G = F * K`. `F`, `K` và `G` là phổ của ảnh, kernel và ảnh lọc. Kernel cần đặt đúng gốc và dùng chung kích thước. Với dãy `[2, 6, 10, 14]` và kernel hai mẫu `[0,5, 0,5]`, giá trị đầu bằng trung bình mẫu đầu và mẫu cuối, tức 8. Biên tuần hoàn làm hai mép chạm nhau. Muốn mô phỏng một quy tắc biên khác phải đệm ảnh và cắt kết quả cho phù hợp.

Sai số căn trung bình bình phương (Root Mean Squared Error, RMSE) là `sqrt(mean((estimate - truth)**2))`, tính bằng mức xám. Với lệch 0 và 4 mức, RMSE là `sqrt(8) ≈ 2,83`. Trong bài này, lấy chênh lệch trung bình giữa hai cột kề biên làm thước đo độ sắc của một cạnh đã biết. Nếu hai cột là 60 và 180, chênh lệch bằng 120 mức. Cần ảnh chuẩn để tính RMSE đáng tin cậy.

```text
ảnh → FFT → phổ phức × đáp ứng lọc → FFT ngược → ảnh ước lượng
                 ↓
             log biên độ để xem
```

## Thực hành trên Colab

### Ô chuẩn bị – Cài thư viện nếu thiếu

Nếu notebook mới báo thiếu thư viện, chạy ô cài đặt riêng rồi chạy lại từ Ô 1. Bỏ qua nếu các thư viện đã có sẵn.

```python
%pip install numpy matplotlib scikit-image
```

### Ô 1 – Kiểm tra tích chập tuần hoàn trên một hàng

Dùng dữ liệu tự tạo. Đầu ra là hai dãy số giống nhau trong sai số dấu phẩy động.

```python
import matplotlib.pyplot as plt
import numpy as np

row = np.array([2, 6, 10, 14], dtype=float)
kernel = np.array([0.5, 0.5, 0, 0])
spatial = (row + np.roll(row, 1)) / 2
# Giữ hệ số phức đến khi đã đổi ngược.
spectral = np.fft.ifft(np.fft.fft(row) * np.fft.fft(kernel)).real
print(spatial, spectral, np.allclose(spatial, spectral))
```

```text
[ 8.  4.  8. 12.] [ 8.  4.  8. 12.] True
```

### Ô 2 – Tìm tần số của sọc đã biết

Chạy sau Ô 1. Ảnh 128 × 128 có một cạnh dọc và sọc ngang chu kỳ 8 pixel. Nhiễu được cộng theo số thực để tránh cắt dải.

```python
y, x = np.indices((128, 128))
truth = np.where(x < 64, 60.0, 180.0)
noisy = truth + 22 * np.cos(2 * np.pi * y / 8)
spectrum = np.fft.fft2(noisy)
# Trung bình theo cột làm yếu thay đổi theo phương ngang của ảnh.
profile = noisy.mean(axis=1)
amplitude = np.abs(np.fft.rfft(profile - profile.mean()))
peak = int(amplitude.argmax())
print("Chỉ số:", peak, "chu kỳ/pixel:", peak / profile.size)
```

```text
Chỉ số: 16 chu kỳ/pixel: 0.125
```

### Ô 3 – So lọc trung bình và chặn cặp đỉnh

Chạy sau Ô 2. Lọc trung bình 3 × 3 dùng biên đối xứng qua phép `reflect`. Chặn tần số dùng biên tuần hoàn. Với tín hiệu tự tạo, sọc tuần hoàn khớp hoàn toàn với lưới.

```python
pad = np.pad(noisy, 1, mode="reflect")
windows = np.lib.stride_tricks.sliding_window_view(pad, (3, 3))
blur = windows.mean(axis=(-2, -1))
blocked = spectrum.copy()
blocked[peak, 0] = 0
blocked[-peak, 0] = 0  # Giữ đối xứng để ảnh tái tạo là số thực.
restored = np.fft.ifft2(blocked).real

for name, image in zip(("Nhiễu", "Trung bình", "Chặn đỉnh"),
                       (noisy, blur, restored)):
    rmse = np.sqrt(np.mean((image - truth) ** 2))
    edge = np.abs(image[:, 64] - image[:, 63]).mean()
    print(f"{name}: RMSE {rmse:.2f}, chênh qua cạnh {edge:.1f}")
```

```text
Nhiễu: RMSE 15.56, chênh qua cạnh 120.0
Trung bình: RMSE 13.44, chênh qua cạnh 40.0
Chặn đỉnh: RMSE 0.00, chênh qua cạnh 120.0
```

### Ô 4 – Xem phổ và ảnh cùng dải sáng

Chạy sau Ô 3. Các đỉnh dọc trong phổ tương ứng sọc ngang của ảnh.

```python
fig, axes = plt.subplots(1, 3, figsize=(10, 4))
axes[0].imshow(noisy, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Ảnh nhiễu")
log_magnitude = np.log1p(np.abs(np.fft.fftshift(spectrum)))
axes[1].imshow(log_magnitude, cmap="magma")
axes[1].set_title("Log biên độ")
axes[2].imshow(restored, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Sau chặn đỉnh")
for ax in axes:
    ax.axis("off")
plt.show()
```

## Phân tích lỗi

- **Tái tạo sai hình dù phổ trông hợp lý.** Kiểm tra đã dùng phổ phức và hoàn tác `fftshift` trước khi đổi ngược.
- **Vệt giả ở mép.** Kiểm tra ảnh có khớp với biên tuần hoàn hay cần đệm. Khi lọc mạnh bằng ngưỡng phổ sắc, vùng quanh biên cũng có thể xuất hiện gợn.
- **Đã giảm RMSE nhưng chữ mờ hơn.** Đo thêm chênh qua cạnh. Ô 3 minh họa sự đánh đổi trên cùng dữ liệu.
- **Giải mờ làm nhiễu mạnh hơn.** Nếu hệ số của hàm lan điểm ở một tần số chỉ bằng 0,1 thì chia để đảo quá trình sẽ khuếch đại cả nhiễu ở đó gấp 10. Phương pháp phục hồi thực tế cần kiểm soát mức khuếch đại và kiểm tra trên dữ liệu độc lập.

## Ứng dụng

- Số hóa tài liệu giảm sọc có chu kỳ từ máy quét.
- Hiển vi ước lượng độ sắc sau khử nhiễu để bảo toàn ranh giới nhỏ.
- Kiểm định bề mặt đọc tần số lặp của vân trên vật liệu.

## Tóm tắt

- DC biểu diễn tổng pixel theo quy ước dùng trong bài.
- Cần cả biên độ và pha để tái tạo ảnh đúng.
- Tác động lên nhiễu và độ nét cần được đo riêng.

```text
Quan sát → tìm mức lặp → chọn lọc → tái tạo → đo nhiễu và nét
```

## Trắc nghiệm

1. (Hiểu) DC của ảnh trong NumPy là gì? A. Tổng · B. Trung vị · C. Cạnh lớn nhất · D. Số hàng.
2. (Hiểu) Đổi ngược phổ cần gì? A. Chỉ log biên độ · B. Chỉ pha · C. Phổ phức · D. Histogram.
3. (Hiểu) Lọc thông thấp chủ yếu giữ gì? A. Sọc sát · B. Biến thiên chậm · C. Nhiễu xung · D. Vị trí mép ảnh.
4. (Hiểu) `fftshift` đặt DC ở đâu? A. Góc dưới · B. Góc trên · C. Bất kỳ · D. Giữa.
5. (Vận dụng) Sọc lặp mỗi 5 pixel có tần số nào? A. 5 · B. 0,5 · C. 0,2 · D. 0,1 chu kỳ/pixel.
6. (Vận dụng) Ảnh 2 × 3 toàn mức 4 có DC bao nhiêu? A. 4 · B. 24 · C. 12 · D. 6.
7. (Vận dụng) Kernel hai mẫu 0,5 và 0,5 cho đầu ra nào từ hai mức 10 và 30? A. 20 · B. 40 · C. 15 · D. 10.
8. (Vận dụng) Nếu cả hai pixel sai 3 mức, RMSE bằng gì? A. 6 · B. 9 · C. 1,5 · D. 3.
9. (Phân tích) Tại sao xóa cả hai đỉnh đối xứng? A. Đổi shape · B. Giữ đối xứng liên hợp · C. Đổi DC · D. Chuyển RGB.
10. (Phân tích) Lọc A giảm RMSE nhưng chênh qua cạnh giảm một nửa. Kết luận nào phù hợp? A. Ảnh luôn nét hơn · B. RMSE sai · C. Cần báo cả hai kết quả · D. Ảnh mất mọi cạnh.

## Bài tập thực hành

### Cơ bản

Sau Ô 1, đổi dãy thành `[1, 3, 5, 7]`. Tính mẫu đầu bằng tay rồi đối chiếu hai dãy.

```python
# TODO: Đổi row và kiểm tra allclose.
```

### Trung bình

Sau Ô 3, cộng sọc nhân tạo vào ảnh camera. Đo RMSE so với ảnh gốc và quan sát một vùng có chi tiết lặp. [Nguồn ảnh camera](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera)

```python
from skimage import data

camera = data.camera().astype(float)
# TODO: Tạo sọc, chặn thành phần tương ứng rồi đo RMSE.
```

### Thử thách

Thêm sọc có số chu kỳ không nguyên trên chiều cao ảnh. Tiêu chí là báo RMSE trước/sau hai bộ lọc và giải thích bằng hình phổ vì sao cách chỉ chặn một cặp chỉ số còn sót nhiễu.

```python
# TODO: Tạo số chu kỳ không nguyên và so hai bộ lọc.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Phổ gồm hai thông tin nào? | Biên độ và pha. |
| Phổ đã dịch đặt DC ở đâu? | Tâm. |
| Tích chập tuần hoàn tương ứng với gì? | Nhân các hệ số phổ. |
| Xóa đúng tần số phù hợp với nhiễu nào? | Nhiễu lặp đều. |
| Vì sao cần đo độ sắc riêng? | Ảnh ít sai hơn theo RMSE vẫn có thể mờ cạnh. |

## Đọc thêm và chuẩn bị bài sau

CV1.10 chuyển từ phổ toàn ảnh sang mô tả các vùng quanh điểm đặc trưng. Điều gì ở một góc tấm thẻ giúp nhận ra nó trong ảnh mới? [Fourier trong OpenCV](https://docs.opencv.org/5.0/py_tutorials/py_imgproc/py_transforms/py_fourier_transform/py_fourier_transform.html)

## Đáp án và lời giải

1. **A.** DC cộng mọi pixel. B là thống kê thứ tự, C đo biên, D đo kích thước.
2. **C.** Phổ phức giữ cả hai thông tin. A và B thiếu một phần, D mất tọa độ.
3. **B.** Biến thiên chậm là tần số thấp. A và C chứa thành phần cao, D là vị trí.
4. **D.** Chỉ số 0 được chuyển vào giữa. A, B và C không theo quy tắc dịch.
5. **C.** Lấy 1 chia 5. A là chu kỳ, B là một chu kỳ trên hai pixel, D là một trên mười.
6. **B.** Sáu pixel nhân 4. A là mức xám, C đếm nửa, D là số pixel.
7. **A.** Hai nửa góp 5 và 15. B cộng thẳng, C và D chỉ phản ánh một phần.
8. **D.** Căn trung bình của hai giá trị 9 là 3. A cộng sai số, B là MSE, C chia sai.
9. **B.** Ảnh thực có phổ đối xứng liên hợp. A và C không đổi, D là đổi kênh.
10. **C.** Hai thước đo trả lời hai câu hỏi. A trái với số cạnh, B thiếu căn cứ, D suy diễn quá mức.

### Lời giải thực hành

Sau các ô chính. Dãy cơ bản bắt đầu bằng `(1 + 7)/2 = 4` và cho `[4, 2, 4, 6]` theo cả hai cách. Dùng hàm sau cho ảnh thật và thử thách.

```python
from skimage import data

def compare_notch(reference, cycles, bands):
    h = reference.shape[0]
    stripe = 22 * np.cos(2 * np.pi * cycles * np.arange(h) / h)
    corrupt = reference + stripe[:, None]
    freq = np.fft.fft2(corrupt)
    print(f"Trước lọc: {np.sqrt(np.mean((corrupt-reference)**2)):.2f}")
    for band in bands:
        filtered = freq.copy()
        for index in band:
            filtered[index, 0] = filtered[-index, 0] = 0
        estimate = np.fft.ifft2(filtered).real
        print(band, round(np.sqrt(np.mean((estimate-reference)**2)), 2))

compare_notch(data.camera().astype(float), 48, [(48,)])
compare_notch(truth, 16.5, [(16,), (15, 16, 17, 18)])
```

```text
Trước lọc: 15.56
(48,) 0.53
Trước lọc: 15.56
(16,) 12.09
(15, 16, 17, 18) 4.9
```

Quan sát dải tần quanh đỉnh ở trường hợp không nguyên. Trên hình, vạch 16 và 17 cùng có biên độ đáng kể.

```python
cycles = 16.5
profile = 22 * np.cos(2 * np.pi * cycles * np.arange(128) / 128)
band = np.abs(np.fft.rfft(profile)) / profile.size
plt.stem(np.arange(10, 24), band[10:24])
plt.xlabel("Số chu kỳ trên 128 pixel")
plt.ylabel("Biên độ chuẩn hóa (mức xám)")
plt.show()
```

Khi chặn trên ảnh camera, có thể xóa cả một phần nội dung thật cùng tần số với sọc. Với 16,5 chu kỳ, năng lượng nhiễu trải sang nhiều chỉ số nên chặn thêm các chỉ số gần đỉnh có thể giảm sai số trong thí nghiệm. Với ảnh khác, phải kiểm tra chi tiết thật bị mất khi mở rộng dải chặn.
