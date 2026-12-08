# Báo cáo phần 1–3 — Giới thiệu, dữ liệu và phương pháp KNN

## 1. Giới thiệu, mục tiêu và đóng góp của đề tài

Đề tài xem xét hai câu hỏi dự đoán trong chăm sóc sức khỏe:

1. **Phân loại bệnh tim trên Cleveland.** Từ thông tin khám và xét nghiệm trong hồ sơ hiện tại, mô hình có thể nhận biết bệnh tim theo nhãn của bộ dữ liệu hay không?
2. **Dự đoán tái nhập viện sớm trên Diabetes.** Từ thông tin có đến lúc xuất viện, mô hình có thể nhận biết lượt điều trị nào sẽ được ghi nhận tái nhập viện trong dưới 30 ngày hay không?

Nhóm so sánh KNN, Logistic Regression và CatBoost **riêng trên từng bộ dữ liệu**. Trước hết, nhóm xem mô hình xếp các mẫu dương tính cao đến đâu, dùng ROC-AUC cho Cleveland và Average Precision (AP) cho Diabetes. Sau khi đổi xác suất thành nhãn, nhóm đếm số ca bỏ sót và số ca báo nhầm. Ví dụ, trên Diabetes, bỏ sót là dự đoán nhãn 0 cho một lượt thực sự được ghi nhận tái nhập viện dưới 30 ngày. Báo nhầm là dự đoán nhãn 1 cho lượt có nhãn thật 0.

Nghiên cứu còn dùng Split Conformal Prediction để xem tại mức bao phủ mục tiêu 90% hoặc 95%, bao nhiêu mẫu nhận được một nhãn, bao nhiêu mẫu nhận cả hai nhãn và bao nhiêu mẫu nhận tập rỗng. Phần dữ liệu và phương pháp KNN đóng góp danh sách chia mẫu dùng chung, kiểm tra trùng bệnh nhân giữa các tập, cùng kết quả thử sáu cấu hình KNN trên hai bài toán. [Quy ước thực nghiệm của nhóm](../QUY_UOC_VA_PHAN_CONG_NHOM.md)

### 1.1. Ý nghĩa của hai bài toán

Cleveland xem xét tình trạng bệnh tại thời điểm đã có thông tin khám và xét nghiệm. Diabetes dự đoán một sự kiện xảy ra sau khi xuất viện. Vì vậy, đầu vào phải phù hợp với thời điểm dự đoán của từng bài toán. Ví dụ, trên Diabetes, số lượt nhập viện trước đó là thông tin có thể dùng, còn kết quả tái nhập viện của lượt đang xét chỉ dùng để gán nhãn.

### 1.2. Cơ sở để so sánh ba mô hình

Mỗi mô hình xuất xác suất và nhãn dự đoán cho từng mẫu test. Bảng đối chiếu dùng mã mẫu và nhãn thật để kiểm tra cả ba mô hình được chấm trên cùng **61 hồ sơ Cleveland** và **20.031 lượt Diabetes**. Nhờ đó, khi hai mô hình đưa ra dự đoán khác nhau, có thể truy lại đúng hồ sơ và so với cùng một nhãn thật. [Bảng đối chiếu mẫu](../algorithm/KNN/artifacts/test_alignment.csv)

## 2. Dữ liệu và phân tích khám phá

| Đặc điểm | Cleveland | Diabetes |
|---|---|---|
| Nguồn UCI | Heart Disease, chỉ dùng bộ Cleveland. DOI `10.24432/C52P4X` | Diabetes 130-US Hospitals, 1999–2008. DOI `10.24432/C5230J` |
| Một dòng đại diện cho | Một hồ sơ bệnh nhân | Một lượt nằm viện |
| Số mẫu sử dụng | 303 hồ sơ | 99.340 lượt của 69.987 bệnh nhân |
| Đầu vào | 13 đặc trưng, gồm 5 biến số và 8 biến phân loại | 44 đặc trưng, gồm 8 biến số và 36 biến phân loại |
| Nhãn 1 | `num > 0`, có bệnh tim theo nhãn UCI | `readmitted = <30`, có ghi nhận tái nhập viện dưới 30 ngày |
| Nhãn 0 | `num = 0` | `readmitted = >30` hoặc `NO` |
| Tỷ lệ dương tính | 139/303 (45,87%) | 11.314/99.340 (11,39%) |

### 2.1. Cleveland

Nhóm giữ đủ 303 hồ sơ. Các đầu vào gồm tuổi, huyết áp lúc nghỉ, cholesterol, nhịp tim tối đa và các thông tin chẩn đoán như `ca` và `thal`. Dữ liệu có 4 giá trị thiếu ở `ca` và 2 ở `thal`. Kết quả áp dụng cho tình huống đã có các thông tin trong hồ sơ.

Cleveland có tỷ lệ dương tính 45,87% nhưng số hồ sơ ít. Trong tập test 61 hồ sơ, có 28 ca dương tính. Chỉ một ca dương bị bỏ sót cũng làm recall thay đổi khoảng 3,57 điểm phần trăm. Vì vậy, khi đọc kết quả cần xem cả số ca và tỷ lệ. [Mô tả dữ liệu Cleveland](../data/metadata/heart_data_card.md) · [Thống kê Cleveland](../data/metadata/heart_summary.json)

### 2.2. Diabetes

Từ 101.766 lượt ban đầu, nhóm loại 2.423 lượt có mã xuất viện thuộc nhóm tử vong hoặc chăm sóc cuối đời (`11, 13, 14, 19, 20, 21)), rồi loại thêm 3 lượt có giới tính ghi `Unknown/Invalid`. Các đặc trưng giữ lại gồm thời gian nằm viện, số lần sử dụng dịch vụ y tế, mã chẩn đoán và thông tin thuốc. Đầu vào loại các trường định danh, nhãn gốc và nhãn dẫn xuất, cùng `weight`, `payer_code` và `medical_specialty`. Trong các biến giữ lại, `race` thiếu 2.232 giá trị. Ba cột `diag_1`, `diag_2` và `diag_3` lần lượt thiếu 20, 356 và 1.419 giá trị. [Mô tả dữ liệu Diabetes](../data/metadata/readmission_data_card.md)

- **Lớp tái nhập viện sớm ít gặp.** Chỉ 11,39% số lượt có nhãn 1. Nếu luôn dự đoán nhãn 0, độ chính xác vẫn khoảng 88,61% nhưng recall cho lớp dương bằng 0. Vì vậy, nhóm dùng AP để đánh giá khả năng xếp các lượt dương lên đầu danh sách.
- **Một bệnh nhân có thể xuất hiện nhiều lần.** Có 16.341 trong 69.987 bệnh nhân có từ hai lượt trở lên, tính theo `patient_nbr` trên dữ liệu đã lọc. Nếu chia theo từng lượt, các lượt của cùng một người có thể rơi vào cả tập học và tập đánh giá. Nhóm giữ tất cả lượt của một người trong cùng một tập. Với Conformal, mỗi tập hiệu chỉnh và kiểm tra chỉ lấy một lượt mỗi người, chọn lượt có `encounter_id` nhỏ nhất. [Dữ liệu Diabetes đã lọc](../data/processed/readmission.csv) · [Danh sách lượt dùng cho Conformal](../data/splits/readmission_conformal.csv)

### 2.3. Kiểm tra dữ liệu và minh họa mã nguồn

| Tập | Cleveland (dương / hồ sơ) | Diabetes (dương / lượt) | Bệnh nhân Diabetes |
|---|---:|---:|---:|
| `fit` | 78 / 169 | 6.649 / 59.372 | 42.013 |
| `threshold` | 17 / 37 | 1.152 / 9.854 | 6.999 |
| `calibration` | 16 / 36 | 1.194 / 10.083 | 7.024 |
| `test` | 28 / 61 | 2.319 / 20.031 | 13.951 |

Trong cả bốn tập Diabetes, số lượt lớn hơn số bệnh nhân vì một người có thể đóng góp nhiều lượt. Riêng phần Conformal chọn một lượt mỗi bệnh nhân, nên số mẫu hiệu chỉnh giảm từ 10.083 xuống 7.024 và số mẫu test giảm từ 20.031 xuống 13.951. Các chỉ số phân loại thông thường vẫn tính trên đủ 20.031 lượt test. [Bảng số mẫu theo tập](../data/metadata/experiment_split_counts.csv)

Hai bộ đều có 0 dòng trùng toàn bộ đặc trưng đầu vào. Diabetes có 0 mã lượt trùng. Các tệp chia mẫu chỉ ra vị trí từng dòng, còn danh sách đặc trưng xác định rõ những cột nào được đưa vào mô hình. Ví dụ dưới đây lấy `X`, `y` và kiểm tra giao ID bệnh nhân giữa mọi cặp tập Diabetes. [Hàm nạp và kiểm tra dữ liệu](../benchmark/cohort.py) · [Kết quả kiểm tra dữ liệu](../data/metadata/experiment_cohort_audit.json)

```python
from itertools import combinations

from benchmark.cohort import PARTS, load_cohort

df, splits, features, _ = load_cohort("readmission")
X, y = df[features], df["y"]
patients = {part: set(df.iloc[splits[part]]["patient_nbr"]) for part in PARTS}

for a, b in combinations(PARTS, 2):
    assert patients[a].isdisjoint(patients[b]), f"Trùng bệnh nhân giữa {a} và {b}"
```

## 3. Phương pháp học máy — KNN

### 3.1. Mô hình tạo dự đoán bằng cách nào?

KNN tìm `k` hồ sơ gần nhất trong tập huấn luyện rồi dùng nhãn của các hồ sơ đó để bỏ phiếu. Độ gần được đo bằng khoảng cách Euclid, tức căn bậc hai của tổng bình phương chênh lệch giữa các đặc trưng đã xử lý.

- **Bỏ phiếu đều.** Mỗi láng giềng có một phiếu. Nếu 3 trong 5 láng giềng có nhãn 1 thì xác suất lớp 1 là 3/5 = 0,60.
- **Bỏ phiếu theo nghịch đảo khoảng cách.** Láng giềng có khoảng cách `d` nhận trọng số `1/d`, nên láng giềng gần có nhiều ảnh hưởng hơn. Xác suất lớp 1 bằng tổng trọng số của láng giềng có nhãn 1 chia cho tổng trọng số của cả nhóm. Nếu có khoảng cách bằng 0, chỉ các láng giềng ở đúng vị trí đó được bỏ phiếu. Khi bằng khoảng cách, mã chạy ưu tiên `row_id` nhỏ hơn.

Đoạn mã dưới đây tìm láng giềng và lấy xác suất lớp 1 cho từng cấu hình trong một fold. Mỗi fold tìm chính xác 31 láng giềng theo lô 192 mẫu. Cấu hình `k=5` hoặc `k=15` dùng phần đầu của cùng danh sách, giúp giảm số phép tính trên Diabetes. [Tìm láng giềng và bỏ phiếu](../algorithm/KNN/neighbors.py) · [Vòng lặp thử cấu hình](../algorithm/KNN/run_knn.py)

```python
from algorithm.KNN.neighbors import (
    K_VALUES, WEIGHTS, EuclideanNeighbors, positive_probability,
)

search = EuclideanNeighbors(train, numeric, categorical)
distances, indices = search.neighbors(val)

for k in K_VALUES:
    for weighting in WEIGHTS:
        p = positive_probability(search.y, distances, indices, k, weighting)
        # p chứa xác suất lớp 1 của từng mẫu trong fold kiểm định.
```

### 3.2. Dữ liệu cần được xử lý ra sao?

Ở mô hình Cleveland cuối, cholesterol trong tập `fit` có trung bình **249,26 mg/dL** và độ lệch chuẩn **48,24 mg/dL**. Hồ sơ 271 có giá trị **228 mg/dL**, nên sau chuẩn hóa còn `(228 − 249,26) / 48,24 ≈ −0,44`. Dấu âm cho biết giá trị nằm dưới trung bình của tập học. [Dữ liệu Cleveland](../data/processed/heart.csv) · [Bản chia mẫu](../data/splits/heart.json)

- **Biến số.** Điền giá trị thiếu bằng trung vị rồi chuẩn hóa z-score bằng `StandardScaler`, theo công thức `z = (x − trung bình) / độ lệch chuẩn`. Ví dụ, trước khi chuẩn hóa, chênh 20 mg/dL cholesterol đóng góp 400 vào bình phương khoảng cách, còn chênh 5 năm tuổi đóng góp 25. Chuẩn hóa giúp giảm ảnh hưởng của đơn vị đo lên việc chọn láng giềng.
- **Biến phân loại.** Mã hóa one-hot thành các cột 0/1. Giá trị thiếu có cột riêng. Hạng mục chưa gặp khi huấn luyện được mã hóa thành toàn số 0 trong nhóm cột tương ứng. Với Diabetes, chuỗi `None` ở cột kết quả xét nghiệm được giữ như một hạng mục riêng.

Trung vị, thống kê chuẩn hóa và danh sách hạng mục đều được xác định từ phần huấn luyện của mỗi fold. Phần kiểm định dùng lại các giá trị đó. Khi huấn luyện mô hình cuối, các bước tiền xử lý được học lại trên toàn bộ tập `fit`. [Mã tiền xử lý KNN](../algorithm/KNN/neighbors.py)

### 3.3. Nhóm đã thử và chọn tham số nào?

Thử `k = 5, 15, 31`, mỗi giá trị kết hợp với hai cách bỏ phiếu. Cleveland dùng kiểm định chéo phân tầng 5 fold, còn Diabetes dùng 3 fold phân tầng theo nhóm bệnh nhân. Các lần chia dùng seed 42. Cấu hình được chọn theo điểm trung bình cao nhất trên tập kiểm định của các fold. Khi bằng điểm, ưu tiên `k` lớn hơn rồi đến bỏ phiếu đều.

| Số láng giềng | Cách bỏ phiếu | Cleveland ROC-AUC | Diabetes AP |
|---:|---|---:|---:|
| 5 | Đều | 0,8924 ± 0,0465 | 0,1367 ± 0,0053 |
| 5 | Nghịch đảo khoảng cách | 0,8998 ± 0,0440 | 0,1452 ± 0,0064 |
| 15 | Đều | 0,8993 ± 0,0234 | 0,1561 ± 0,0068 |
| 15 | Nghịch đảo khoảng cách | 0,9049 ± 0,0184 | 0,1675 ± 0,0076 |
| 31 | Đều | 0,9083 ± 0,0281 | 0,1709 ± 0,0047 |
| **31** | **Nghịch đảo khoảng cách** | **0,9112 ± 0,0227** | **0,1807 ± 0,0052** |

Các ô ghi điểm trung bình ± độ lệch chuẩn qua các fold. Hai phép so sánh dưới đây lần lượt giữ cố định cách bỏ phiếu và số láng giềng.

- **Ảnh hưởng của số láng giềng.** Với trọng số nghịch đảo, tăng `k` từ 5 lên 31 làm ROC-AUC trung bình trên Cleveland tăng từ **0,8998 lên 0,9112**, và AP trên Diabetes tăng từ **0,1452 lên 0,1807**. Dùng nhiều láng giềng hơn giúp một hồ sơ riêng lẻ ít chi phối kết quả, nhưng có thể đưa thêm các hồ sơ ít giống vào nhóm bỏ phiếu.
- **Ảnh hưởng của cách bỏ phiếu.** Giữ `k = 31`, đổi từ phiếu đều sang trọng số nghịch đảo làm ROC-AUC trung bình trên Cleveland tăng từ **0,9083 lên 0,9112**, và AP trên Diabetes tăng từ **0,1709 lên 0,1807**. Các chênh lệch này phản ánh sáu cấu hình đã thử trên hai bộ dữ liệu.

Cả hai bộ chọn **`k = 31` và bỏ phiếu theo nghịch đảo khoảng cách**, sau đó huấn luyện lại bằng toàn bộ tập `fit`. [Bảng CV Cleveland](../algorithm/KNN/artifacts/heart/cv_results.csv) · [Bảng CV Diabetes](../algorithm/KNN/artifacts/readmission/cv_results.csv)

### 3.4. Ví dụ bỏ phiếu từ kết quả Cleveland

Bảng trích ba láng giềng gần nhất của hồ sơ **ID 271**. Trọng số của láng giềng 174 lớn hơn trọng số của láng giềng 0 vì khoảng cách ngắn hơn. [Danh sách láng giềng đã lưu](../algorithm/KNN/artifacts/heart/error_neighbors.csv)

| Hạng | ID láng giềng | Nhãn thật | Khoảng cách | Trọng số `1/d` |
|---:|---:|---:|---:|---:|
| 1 | 174 | 1 | 2,2362 | 0,4472 |
| 2 | 0 | 0 | 2,6666 | 0,3750 |
| 3 | 290 | 1 | 2,9055 | 0,3442 |

Trong cả 31 láng giềng, 23 mang nhãn 1. Bỏ phiếu đều cho điểm lớp 1 là `23/31 ≈ 0,742`. Với cấu hình đã chọn, tổng trọng số của lớp 1 khoảng 7,038 trên tổng 9,537, nên xác suất lưu trong bảng dự đoán là **0,738** khi làm tròn. Xác suất này vượt ngưỡng 0,1533 nên KNN dự đoán nhãn 1. Nhãn thật là 0, vì vậy đây là một ca báo nhầm. [Bảng dự đoán KNN trên Cleveland](../algorithm/KNN/artifacts/heart/test_predictions.csv)
