# Bài CV2.8 – Dữ liệu ảnh và thiết kế thí nghiệm

## Sau bài này bạn có thể

- Chia ảnh theo nguồn và kiểm tra nhóm có bị đi qua ranh giới hay không.
- Tìm ảnh trùng chính xác và lập danh sách nhãn cần người kiểm tra.
- Thiết kế đối chứng đổi một yếu tố với cùng dữ liệu gốc và ngân sách.

## Ôn nhanh

Ôn chia tập ở 1.11, biến đổi train ở CV2.4 và checkpoint ở CV2.6. Buổi 1 kiểm tra dữ liệu và chia nhóm. Buổi 2 chạy đối chứng cùng ngân sách.

## Ca kiểm tra từ dây chuyền

Một bộ ảnh có nhiều khung hình liên tiếp của cùng chiếc hộp. Điểm validation rất cao, nhưng giảm khi đưa hộp từ ca sản xuất mới. Hãy kiểm tra nguồn của các ảnh trước khi chỉnh mô hình.

## Trực giác

Chấm hai phiên bản chỉ khác vài pixel giống như hỏi lại một câu trong bài luyện tập. Muốn biết học sinh làm được bài mới, cần giữ riêng cả nhóm câu có cùng nguồn. Với ảnh, nhóm có thể là một vật, một clip hoặc một phiên chụp.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa và ví dụ |
|---|---|
| Source group (nhóm nguồn) | Các ảnh phụ thuộc nhau do cùng vật hoặc phiên. Hai crop của một ảnh cùng nhóm. |
| Data leakage (rò rỉ dữ liệu) | Thông tin từ tập giữ riêng ảnh hưởng việc học. Ví dụ ảnh gốc ở train nhưng crop của nó ở validation. |
| Exact duplicate (ảnh trùng chính xác) | Hai ảnh có cùng nội dung pixel sau một quy ước đọc cố định. Tệp đổi tên vẫn có thể trùng. |
| Label audit (rà nhãn) | Mở ảnh và nhãn cạnh nhau để kiểm tra. Ví dụ hai bản của cùng ảnh mang nhãn 3 và 8. |
| Controlled experiment (thí nghiệm đối chứng) | So hai cấu hình thay đổi một yếu tố đã định. Ví dụ cùng mô hình và ngân sách, chỉ đổi cách tạo bản thứ hai. |

### Chọn nhóm theo điều kiện sử dụng

Nếu cần nhận diện vật mới, chia theo ID vật. Nếu cần chạy trên camera hoặc thời điểm mới, cân nhắc chia theo camera hoặc phiên sao cho gần điều kiện triển khai. Chia trên nguồn gốc trước khi sinh crop hay augmentation. Kiểm tra số ảnh mỗi lớp ở mỗi tập vì một phép chia theo nhóm ngẫu nhiên không tự cân bằng lớp.

Nếu train chứa nhóm `{A, B, C}` và validation chứa `{C, D}`, giao có 1 nhóm. Tỉ lệ nhóm validation đã thấy là `|train ∩ val| / |val| = 1/2`. Tử số và mẫu số đếm nhóm. Mục tiêu cho đánh giá nguồn mới là 0.

### Rà ảnh và chốt phép so

Đọc ảnh về cùng quy ước về kênh, shape và kiểu. Dùng dấu vân tay của dữ liệu pixel để tìm bản trùng chính xác. Bản cắt hoặc nén lại có thể cho dấu khác. Với ảnh gần trùng, dùng thông tin clip hoặc tìm ứng viên bằng độ giống rồi mở cặp ảnh. Khi cùng ảnh có hai nhãn, rà lại theo hướng dẫn gán nhãn. Một dự đoán sai chỉ là tín hiệu để kiểm tra.

Trước khi chạy đối chứng, chốt split, chỉ số, cách lưu kết quả, loại mô hình và giới hạn thử. Nếu mỗi ảnh train được lặp hai lần ở một cấu hình và sinh một bản dịch ở cấu hình kia, cả hai có cùng số hàng. Với 300 ảnh gốc và hai lượt trên mỗi ảnh, mỗi cấu hình nhận 600 hàng. Cả hai dùng cùng giới hạn tối ưu. Bộ giải có thể dừng ở số vòng khác nhau nên ghi số vòng thực tế.

## Thực hành trên Colab

### Ô chuẩn bị – Cài thư viện nếu thiếu

Chạy riêng ô này nếu thiếu thư viện.

```python
%pip install numpy scikit-learn
```

### Ô 1 – Tạo hai bản cho mỗi nguồn

Dùng ảnh chữ số 8 × 8. Dữ liệu mẫu không cung cấp ID người viết trong bài này. Ta dùng chỉ số của ảnh gốc làm nhóm cho bản gốc và bản dịch, nên kết quả minh họa chống rò ảnh gốc.

```python
import hashlib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split

digits = load_digits()
roots = digits.images.astype(np.uint8)
labels = digits.target
source_ids = np.arange(len(roots))
shifted = np.zeros_like(roots)
shifted[:, :, 1:] = roots[:, :, :-1]
views = np.concatenate([roots, shifted])
groups = np.tile(source_ids, 2)
view_labels = np.tile(labels, 2)
print(roots.shape, views.shape, np.unique(groups).size)
```

```text
(1797, 8, 8) (3594, 8, 8) 1797
```

### Ô 2 – So chia từng dòng với chia theo nhóm

Sau Ô 1. Kiểm tra giao ID và số lớp. Với chia theo nhóm đúng, giao phải bằng 0.

```python
rows = np.arange(len(views))
row_train, row_val = train_test_split(rows, test_size=.25, random_state=8)
splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=8)
group_train, group_val = next(splitter.split(views, view_labels, groups))

def shared_source(train, val):
    return np.intersect1d(groups[train], groups[val]).size

print("Chia dòng", shared_source(row_train, row_val))
print("Chia theo nhóm", shared_source(group_train, group_val))
print("Số ảnh theo lớp ở val", np.bincount(view_labels[group_val]))
assert shared_source(group_train, group_val) == 0
```

```text
Chia dòng 691
Chia theo nhóm 0
Số ảnh theo lớp ở val [ 86  96  88 102  72 110  86  96  82  82]
```

### Ô 3 – Rà hai tệp trùng có nhãn xung đột

Sau Ô 1. Tạo bản sao của ảnh đầu với một nhãn sai để kiểm tra phép rà. Khi rà dữ liệu thật, đưa cặp phát hiện ra cho người gán nhãn xem lại.

```python
def fingerprints(images):
    # Các ảnh đã cùng kích thước và kiểu uint8 nên so byte được.
    return [hashlib.sha256(image.tobytes()).hexdigest() for image in images]

audit_images = np.concatenate([roots[:16], roots[:1]])
audit_labels = np.r_[labels[:16], (labels[0] + 1) % 10]
seen = {}
for row, key in enumerate(fingerprints(audit_images)):
    if key in seen and audit_labels[row] != audit_labels[seen[key]]:
        print("Cần rà", seen[key], row,
              audit_labels[seen[key]], audit_labels[row])
    seen.setdefault(key, row)
```

```text
Cần rà 0 16 0 1
```

### Ô 4 – So hai cách tạo bản thứ hai

Sau Ô 2. Chia trên ảnh gốc theo nhãn rồi giữ nguồn cố định. Trước khi chạy, chọn accuracy trên validation sạch và ảnh dịch. Đầu ra gồm điểm hai điều kiện và số vòng tối ưu. Đây là thí nghiệm validation, chưa báo điểm test.

```python
train_ids, val_ids = train_test_split(
    source_ids, test_size=.25, stratify=labels, random_state=8
)
assert not np.intersect1d(train_ids, val_ids).size

def flattened(images):
    return images.reshape(len(images), -1) / 16

train_y = np.tile(labels[train_ids], 2)
for name, second in (("Lặp ảnh gốc", roots), ("Dùng ảnh dịch", shifted)):
    train_x = np.concatenate([roots[train_ids], second[train_ids]])
    fit = LogisticRegression(max_iter=400, random_state=8)
    fit.fit(flattened(train_x), train_y)
    clean = fit.score(flattened(roots[val_ids]), labels[val_ids])
    moved = fit.score(flattened(shifted[val_ids]), labels[val_ids])
    print(f"{name}: {len(train_x)} hàng, {fit.n_iter_.max()} vòng, "
          f"sạch {clean:.1%}, dịch {moved:.1%}")
```

```text
Lặp ảnh gốc: 2694 hàng, 81 vòng, sạch 96.4%, dịch 43.3%
Dùng ảnh dịch: 2694 hàng, 99 vòng, sạch 94.0%, dịch 92.4%
```

Kết quả mẫu dùng scikit-learn 1.6.1. Ảnh dịch giúp trong điều kiện đã mô phỏng, đồng thời accuracy trên ảnh sạch giảm. Dùng cả hai cột để quyết định theo điều kiện sử dụng.

## Phân tích lỗi

- **Trùng nhóm dù tên file khác.** So ID nguồn từ manifest, sau đó dùng dấu vân tay tìm bản trùng xuyên tập.
- **Validation thiếu lớp hiếm.** In phân bố theo tập và chọn cách chia nhóm bảo đảm lớp cần đánh giá khi dữ liệu cho phép.
- **Điểm thử nghiệm tăng sau nhiều lần nhìn test.** Khóa test, dùng validation cho các lần thử và chỉ mở test sau khi chốt.
- **Bản dịch bị gán lại nhãn chỉ vì mô hình đoán khác.** Xem ảnh và áp cùng quy tắc nhãn của bài toán.

## Ứng dụng thực tế

- Kiểm định công nghiệp giữ riêng các lô sản xuất.
- Đọc biểu mẫu kiểm tra trên mẫu in và phiên quét chưa thấy.
- Phân loại hàng hóa chia theo ID sản phẩm khi có nhiều góc chụp cùng vật.

## Tóm tắt

- Chọn đơn vị nhóm theo điều kiện triển khai.
- Tách nhóm trước khi sinh biến thể và đo giao ID.
- So cấu hình cùng ngân sách và rà dữ liệu trước khi mở test.

```text
Nguồn ảnh → nhóm và rà nhãn → chia tập → chốt đối chứng → đo validation
```

## Trắc nghiệm

1. (Hiểu) ID tốt nhất để nhóm các crop của cùng ảnh là gì? A. ID ảnh gốc · B. Chỉ số crop · C. Kích thước tệp · D. Mức sáng.
2. (Hiểu) Chốt split trước bước nào? A. Ghi nguồn · B. Đọc manifest · C. Sinh bản tăng cường · D. Chọn đơn vị nhóm.
3. (Hiểu) Hash pixel giống nhau gợi ý điều gì? A. Nhãn chắc chắn chuẩn · B. Trùng nội dung pixel · C. Ảnh khác máy chắc chắn · D. Ảnh có nhiều lớp.
4. (Hiểu) Tập nào dùng chọn cấu hình? A. Test · B. Ảnh bất kỳ · C. Tập ẩn ở nơi khác · D. Validation.
5. (Vận dụng) Train {1, 2}, val {2, 3}. Có bao nhiêu nhóm chung? A. 0 · B. 1 · C. 2 · D. 4.
6. (Vận dụng) 100 ảnh train, một bản thêm mỗi ảnh. Số hàng? A. 50 · B. 101 · C. 200 · D. 300.
7. (Vận dụng) Dùng cùng 80 ảnh validation và đổi đúng phép tăng cường. Biến nào thay đổi? A. Tăng cường · B. Split · C. Nhãn lớp · D. Thước đo.
8. (Vận dụng) Cùng pixel, hai nhãn bất đồng. Nên làm gì? A. Nhân đôi lớp hiếm · B. Bỏ test · C. Tăng số epoch · D. Đọc lại ảnh theo quy tắc nhãn.
9. (Phân tích) Điểm cao trên ảnh cùng clip, thấp trên clip mới. Kiểm tra đầu tiên? A. Tăng độ phân giải · B. Cách nhóm clip và chia tập · C. CPU hay GPU · D. Tăng số lớp.
10. (Phân tích) Hai thử nghiệm khác cả split lẫn mô hình. Có thể quy toàn bộ chênh lệch cho mô hình không? A. Có nếu loss nhỏ · B. Có nếu test lớn · C. Cần so lại trên cùng split · D. Có nếu seed giống.

## Bài tập thực hành

### Cơ bản

Sau Ô 2, tính phần trăm nhóm validation đã xuất hiện trong train khi chia từng dòng.

```python
# TODO: Chia số nhóm chung cho số ID nguồn phân biệt ở validation.
```

### Trung bình

Dùng nhóm từ ảnh Digits ở Ô 1. Kiểm tra trùng pixel xuyên split và xem số mẫu theo lớp. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
# TODO: Giao hai tập fingerprint và in bincount theo split.
```

### Thử thách

Thiết kế một đối chứng mới với hai bản có điều kiện dịch khác nhau. Báo seed, số hàng, điểm sạch và điểm trên hai hướng dịch cố định.

```python
# TODO: Tạo một hướng dịch mới và chốt bảng so trước khi chạy.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Hai crop cùng ảnh nên chia ra sao? | Cùng nhóm nguồn. |
| Hash có tự tìm được bản nén lại không? | Không bảo đảm. |
| Ai chốt nhãn xung đột? | Người rà theo quy tắc nhãn. |
| Đối chứng đổi bao nhiêu yếu tố? | Một yếu tố cần kiểm tra. |
| Test mở khi nào? | Sau khi chốt cấu hình. |

## Đọc thêm và chuẩn bị bài sau

CV2.9 dùng các tập giữ riêng để đo chất lượng theo lớp và hiệu chuẩn độ tự tin. [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)

## Đáp án và lời giải

1. **A.** Crop chung nguồn dùng ID gốc. B tách từng crop, C và D có thể khác giữa các crop.
2. **C.** Tạo biến thể sau chia. A, B và D chuẩn bị thông tin để chia.
3. **B.** Hash giúp tìm bản trùng. A cần rà nhãn, C và D không suy ra được.
4. **D.** Validation dùng chọn. A giữ riêng, B và C không phải tập đã định.
5. **B.** Chỉ có 2 nằm trong cả hai. A bỏ sót, C đếm cả tập, D cộng kích thước.
6. **C.** 100 gốc và 100 bản thêm. A chia đôi, B thêm một hàng, D thêm hai bản mỗi ảnh.
7. **A.** A là biến được thử. B, C và D đều giữ cố định.
8. **D.** Rà để tìm lý do. A và C không sửa nhãn, B làm hỏng đánh giá.
9. **B.** Hai kết quả khác điều kiện nguồn. A, C và D không kiểm tra rò rỉ.
10. **C.** Split là yếu tố gây nhiễu. A, B và D không cố định yếu tố đó.

### Lời giải thực hành

Sau Ô 2. Số nhóm chung chia số ID duy nhất ở val. Phần trùng pixel có thể rỗng vì chia nhóm đã giữ các biến thể với nhau, nhưng các nguồn khác nhau vẫn có thể chứa ảnh giống hệt.

```python
print(shared_source(row_train, row_val) / np.unique(groups[row_val]).size)
a = set(fingerprints(views[group_train]))
b = set(fingerprints(views[group_val]))
print("Hash chung", len(a & b))
print(np.bincount(view_labels[group_train], minlength=10))
print(np.bincount(view_labels[group_val], minlength=10))
```

Sau Ô 4. So hai hướng dịch với cùng số ảnh gốc, số hàng và chỉ số. Điểm phụ thuộc hướng các nét chạm mép.

```python
left = np.zeros_like(roots)
left[:, :, :-1] = roots[:, :, 1:]
for second in (left, shifted):
    rows = np.concatenate([roots[train_ids], second[train_ids]])
    model = LogisticRegression(max_iter=400, random_state=8)
    model.fit(flattened(rows), train_y)
    scores = [model.score(flattened(x[val_ids]), labels[val_ids])
              for x in (roots, left, shifted)]
    print(8, len(rows), [round(score, 3) for score in scores])
```
