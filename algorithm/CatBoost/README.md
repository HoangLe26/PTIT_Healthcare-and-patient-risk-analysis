# THUẬT TOÁN CATBOOST: BÁO CÁO THỰC NGHIỆM VÀ BÀN GIAO NHÓM

* **Người phụ trách:** Khải
* **Thư mục mã nguồn:** `algorithm/CatBoost/`
* **Vị trí Artifacts:** `algorithm/CatBoost/artifacts/`
* **Phần đánh giá dùng chung (ngưỡng $F_2$, hòa điểm, TP/FP/TN/FN):** [`reports/BAO_CAO_PHAN_DUNG_CHUNG_KHAI.md`](../../reports/BAO_CAO_PHAN_DUNG_CHUNG_KHAI.md)

---

## 1. Tổng quan phương pháp và cấu hình huấn luyện

CatBoost là thuật toán **Gradient Boosting trên cây quyết định đối xứng (Oblivious Trees)**, sử dụng *Ordered Target Statistics* để xử lý trực tiếp biến phân loại (categorical) mà không cần One-Hot Encoding và giảm target leakage. Trong toàn bộ pipeline, phép điền trung vị biến số (`fit_preprocessor`) chỉ được học trên tập huấn luyện của từng fold; mọi phép chia Diabetes đều được kiểm tra `assert` không trùng `patient_nbr`.

### 1.1. Cấu hình Cross-Validation, dừng sớm (Early Stopping) và số vòng huấn luyện cuối

| Hạng mục | Dataset A · Cleveland Heart Disease | Dataset B · Diabetes Readmission |
| :--- | :--- | :--- |
| **Danh sách fold CV dùng chung** | `data/splits/heart_cv.csv` (5-fold Stratified, seed 42) | `data/splits/readmission_cv.csv` (3-fold Group theo bệnh nhân, seed 42) |
| **Chỉ số chọn mô hình (CV)** | ROC-AUC | Average Precision (AP) |
| **Lưới siêu tham số (Grid)** | `depth ∈ {4, 6}`, `lr ∈ {0.03, 0.1}`, `l2_leaf_reg ∈ {1, 5}` (8 cấu hình) | `depth ∈ {4, 6}`, `lr ∈ {0.05, 0.1}`, `l2_leaf_reg = 3` (4 cấu hình) |
| **Quy tắc hòa điểm (Tie-breaker)** | Chênh lệch $\le 10^{-5}$: ưu tiên `depth` nhỏ hơn, sau đó `l2_leaf_reg` lớn hơn | Chênh lệch $\le 10^{-5}$: ưu tiên `depth` nhỏ hơn |
| **Dừng sớm trong CV** | `iterations = 300`, `early_stopping_rounds = 30` (theo validation fold) | `iterations = 250`, `early_stopping_rounds = 25` (theo validation fold) |
| **Huấn luyện mô hình cuối (Refit trên `fit`)** | `iterations = 300`, **không dùng early stopping** | `iterations = 300`, **không dùng early stopping** |

### 1.2. Ảnh hưởng của dừng sớm và số vòng huấn luyện cuối

* **Trong giai đoạn CV:** Dừng sớm (`early_stopping_rounds = 30` trên Heart và `25` trên Readmission) giúp tự động dừng khi hàm mất mát trên validation fold không còn cải thiện, hạn chế quá khớp và tiết kiệm thời gian chạy trên 59.372 mẫu Readmission.
* **Trong giai đoạn Refit trên toàn bộ tập `fit`:** Mô hình cuối cố định `iterations = 300` và **không dùng early stopping** để tránh trích thêm một phần dữ liệu từ `fit` hoặc vô tình làm rò rỉ thông tin từ tập `threshold`/`calibration`.
* **Hệ quả quan sát được:**
  * Trên **Dataset A (Heart – chỉ 169 mẫu `fit`)**: việc chạy đủ 300 vòng với `depth = 6, lr = 0.1` làm xác suất dự đoán bị phân cực mạnh về sát $0$ và $1$ (overconfident — `mean_train_roc_auc = 0.9967` so với `mean_cv_roc_auc = 0.9129`). Điều này giữ nguyên thứ hạng phân biệt tốt (ROC-AUC Test = `0.9329`), nhưng kéo ngưỡng $F_2$ xuống rất thấp (`0.0092`) và làm ngưỡng Conformal mức 95% lên tới `0.9995` (tỷ lệ nhãn phân vân cao `98.36%`).
  * Trên **Dataset B (Readmission – 59.372 mẫu `fit`)**: cỡ mẫu lớn giúp 300 vòng hội tụ ổn định, xác suất được hiệu chuẩn tốt hơn nhiều (`Brier Score = 0.0971`, thấp nhất trong 3 mô hình), đồng thời chênh lệch train/CV ở mức kiểm soát được (`0.3053` vs `0.2247`).

---

## 2. Kết quả Cross-Validation và tập Test của CatBoost

### 2.1. Dataset A · Cleveland Heart Disease ($N=303$, `fit=169`, `threshold=37`, `calibration=36`, `test=61`)

**Bảng điểm 5-fold CV (8 cấu hình):**

| `depth` | `learning_rate` | `l2_leaf_reg` | Mean Train ROC-AUC | Mean CV ROC-AUC | Std CV ROC-AUC | Chọn |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 0.03 | 1 | 0.9864 | 0.9059 | 0.0241 | |
| 4 | 0.10 | 1 | 0.9856 | 0.9102 | 0.0310 | |
| 4 | 0.03 | 5 | 0.9888 | 0.9052 | 0.0169 | |
| 4 | 0.10 | 5 | 0.9890 | 0.9069 | 0.0218 | |
| 6 | 0.03 | 1 | 0.9964 | 0.9012 | 0.0170 | |
| 6 | 0.10 | 1 | 0.9961 | 0.8953 | 0.0280 | |
| 6 | 0.03 | 5 | 0.9946 | 0.9117 | 0.0207 | |
| **6** | **0.10** | **5** | **0.9967** | **0.9129** | **0.0252** | **Đã chọn** |

* **Cấu hình tối ưu:** `CatBoost_d6_lr0.1_l2_5` | **Ngưỡng $F_2$:** `0.0092` | **Thời gian chạy:** `91.21s`.
* **Kết quả Test ($N=61$, 28 dương / 33 âm):** **ROC-AUC = `0.9329`**, Average Precision = `0.9268`, **$F_2$ = `0.8589`**, **Recall = `100%`** (`TP = 28, FN = 0`), Specificity = `30.30%` (`TN = 10, FP = 23`), Precision = `54.90%`, Brier Score = `0.1103`.
* **Top 5 đặc trưng quan trọng nhất:** `thal` (16.55%), `ca` (14.39%), `cp` (12.02%), `age` (10.20%), `chol` (9.98%).

### 2.2. Dataset B · Diabetes Readmission ($N=99.340$, `fit=59.372`, `threshold=9.854`, `calibration=10.083`, `test=20.031`)

**Bảng điểm 3-fold Group CV (4 cấu hình):**

| `depth` | `learning_rate` | `l2_leaf_reg` | Mean Train AP | Mean CV AP | Std CV AP | Chọn |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 0.05 | 3 | 0.2739 | 0.2226 | 0.0077 | |
| 4 | 0.10 | 3 | 0.2867 | 0.2220 | 0.0075 | |
| 6 | 0.05 | 3 | 0.2857 | 0.2221 | 0.0078 | |
| **6** | **0.10** | **3** | **0.3053** | **0.2247** | **0.0069** | **Đã chọn** |

* **Cấu hình tối ưu:** `CatBoost_d6_lr0.1_l2_3` | **Ngưỡng $F_2$:** `0.0757` | **Thời gian chạy:** `250.66s`.
* **Kết quả Test ($N=20.031$, 2.319 dương / 17.712 âm):** **Average Precision = `0.2382`**, **ROC-AUC = `0.6700`**, **$F_2$ = `0.4287`**, **Recall = `80.34%`** (`TP = 1.863, FN = 456`), Precision = `14.96%`, Specificity = `40.20%` (`TN = 7.120, FP = 10.592`), Tỷ lệ gắn cờ = `62.18%`, Brier Score = `0.0971`.
* **Top 5 đặc trưng quan trọng nhất:** `number_inpatient` (23.27%), `discharge_disposition_id` (12.28%), `diag_1` (7.58%), `diag_2` (5.29%), `diag_3` (4.25%).

---

## 3. Phân tích lỗi cực biên (Bỏ sót FN và Báo nhầm FP)

Dữ liệu chi tiết lưu tại `artifacts/heart/extreme_errors.csv` và `artifacts/readmission/extreme_errors.csv`.

### 3.1. Dataset A · Heart Disease
* **Ca bỏ sót (FN):** **0 ca thực tế** (CatBoost bắt trúng toàn bộ 28/28 bệnh nhân mắc bệnh tim nhờ ngưỡng $F_2 = 0.0092$).
* **Ca báo nhầm nặng nhất (FP) — `sample_id = 92`:**
  * **Nhãn thật:** `0` | **Xác suất dự đoán:** `0.9838` | **Ngưỡng:** `0.0092` | **Dự đoán:** `1` (Conformal 90% = `1`, Conformal 95% = `Phân vân`).
  * **Giải thích hành vi mô hình:** Bệnh nhân nam 62 tuổi (`age=62, sex=1`), có đồng thời 2 chỉ dấu nguy cơ mạnh nhất trong tập dữ liệu là `thal = 7.0` (khiếm khuyết có thể đảo ngược – đứng thứ 1 về tầm quan trọng 16.55%) và `ca = 3.0` (3 mạch vành chính bị nhuộm màu – đứng thứ 2 với 14.39%), kèm `oldpeak = 1.8`, `slope = 2.0`, `chol = 231`. Tổ hợp đặc trưng này gần như trùng khớp hoàn toàn với nhóm dương tính nặng nên mô hình đẩy xác suất lên 98.38%. Đáng chú ý, ở mức tin cậy 95%, Conformal Prediction chuyển ca này sang trạng thái **Phân vân** (`{0, 1}`).
  * **Hạn chế của cách giải thích:** Tầm quan trọng đặc trưng (`feature_importance`) chỉ phản ánh mức đóng góp trung bình toàn cục, chưa tách riêng được đóng góp cục bộ của từng biến cho riêng bệnh nhân 92; ngoài ra cỡ mẫu `fit` nhỏ (169 mẫu) kết hợp refit 300 vòng làm xác suất bị phóng đại sát biên 1.

### 3.2. Dataset B · Diabetes Readmission
* **Ca bỏ sót nặng nhất (FN) — `encounter_id = 18298074` (`patient_nbr = 5236596`):**
  * **Nhãn thật:** `1` | **Xác suất dự đoán:** `0.0225` | **Ngưỡng:** `0.0757` | **Dự đoán:** `0` (Conformal 90% = `0`, Conformal 95% = `0`).
  * **Giải thích hành vi mô hình:** Bệnh nhi nam `[0-10)` tuổi, nằm viện ngắn (`time_in_hospital = 2` ngày), chỉ có 1 mã chẩn đoán đái tháo đường tuýp 1 (`diag_1 = 250.01`), dùng 5 loại thuốc, xuất viện về nhà bình thường (`discharge_disposition_id = 1`), và **không có bất kỳ lượt nhập viện nội trú/cấp cứu nào trong năm trước** (`number_inpatient = 0, number_emergency = 0, number_outpatient = 0`). Vì hai yếu tố quyết định mạnh nhất (`number_inpatient` và `discharge_disposition_id`) đều ở mức rủi ro rất thấp, mô hình ước lượng xác suất tái nhập viện chỉ 2.25%.
* **Ca báo nhầm nặng nhất (FP) — `encounter_id = 257757342` (`patient_nbr = 88785891`):**
  * **Nhãn thật:** `0` | **Xác suất dự đoán:** `0.7581` | **Ngưỡng:** `0.0757` | **Dự đoán:** `1` (Conformal 90% = `1`, Conformal 95% = `Phân vân`).
  * **Giải thích hành vi mô hình:** Bệnh nhân nữ `[20-30)` tuổi có tiền sử sử dụng dịch vụ y tế rất dày đặc (**11 lượt nhập viện nội trú** `number_inpatient = 11`, **5 lượt cấp cứu** `number_emergency = 5`), có 8 chẩn đoán (`780, 250.03, 784`), thay đổi phác đồ giảm insulin (`insulin = Down, change = Ch`) và **`discharge_disposition_id = 7`** (tự ý bỏ viện / *Left AMA* – nhóm có tỷ lệ tái nhập viện rất cao). Mô hình gán xác suất 75.81% là hoàn toàn nhất quán với dữ liệu lịch sử, nhưng thực tế bệnh nhân không quay lại hệ thống trong 30 ngày.
* **Hạn chế của cách giải thích:** Hồ sơ hành chính bệnh viện không ghi nhận các yếu tố ngoại viện sau xuất viện (tuân thủ thuốc, biến chứng cấp tính tại nhà, chăm sóc gia đình) và không theo dõi được trường hợp bệnh nhân tái nhập viện tại một bệnh viện khác ngoài mạng lưới thu thập dữ liệu.

---

## 4. Đánh giá Split Conformal Prediction (4 dòng bàn giao cho Hoàng)

File bàn giao chuẩn: [`artifacts/conformal_4rows_for_hoang.csv`](artifacts/conformal_4rows_for_hoang.csv). Trên Diabetes, tập hiệu chỉnh (`n_cal = 7.024`) và tập kiểm tra (`n_test = 13.951`) được đọc trực tiếp từ `data/splits/readmission_conformal.csv` (mỗi bệnh nhân 1 lượt có `encounter_id` nhỏ nhất).

| Bộ dữ liệu | Cấu hình | Mức tin cậy | Ngưỡng $q$ | `n_cal` | `n_test` | Độ bao phủ thực tế | Đơn nhãn (0/1) | Nhãn phân vân ({0, 1}) | Tập rỗng ({}) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Heart Disease** | `CatBoost_d6_lr0.1_l2_5` | 90% | 0.9788 | 36 | 61 | **96.72%** | 44.26% | 55.74% | 0.00% |
| **Heart Disease** | `CatBoost_d6_lr0.1_l2_5` | 95% | 0.9995 | 36 | 61 | **100.00%** | 1.64% | 98.36% | 0.00% |
| **Readmission** | `CatBoost_d6_lr0.1_l2_3` | 90% | 0.3397 | 7.024 | 13.951 | **90.65%** | 99.30% | 0.00% | 0.70% |
| **Readmission** | `CatBoost_d6_lr0.1_l2_3` | 95% | 0.8988 | 7.024 | 13.951 | **95.02%** | 72.33% | 27.67% | 0.00% |

---

## 5. So sánh 3 mô hình trên 2 bộ dữ liệu (Kết quả từ `benchmark/run_benchmark.py`)

Cả hai bảng đều được xác nhận khớp 100% `sample_id` và `y_true` giữa KNN, Logistic Regression và CatBoost (lưu tại [`benchmark/results/`](../../benchmark/results)).

### 5.1. Dataset A · Cleveland Heart Disease ($N=61$, chỉ số chính: ROC-AUC)

| Mô hình | ROC-AUC (Chính) | Average Precision | Ngưỡng $F_2$ | $F_2$ Score | Recall | Specificity | Precision | Brier Score | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Hoàng)** | **0.9578** | **0.9527** | 0.1632 | **0.9032** | 1.0000 | **0.5455** | **0.6512** | **0.0887** | 28 | 15 | 18 | 0 |
| **KNN (Tùng)** | 0.9459 | 0.9361 | 0.1533 | 0.8750 | 1.0000 | 0.3939 | 0.5833 | 0.1046 | 28 | 20 | 13 | 0 |
| **CatBoost (Khải)** | 0.9329 | 0.9268 | 0.0092 | 0.8589 | 1.0000 | 0.3030 | 0.5490 | 0.1103 | 28 | 23 | 10 | 0 |

* **Nhận xét:** Trên tập dữ liệu nhỏ (169 mẫu train, 13 đặc trưng), **Logistic Regression** dẫn đầu toàn diện (ROC-AUC `0.9578`, Brier Score `0.0887`, ít báo nhầm nhất với `FP = 15`), tiếp theo là KNN (`0.9459`) và CatBoost (`0.9329`). Cả 3 mô hình khi tối ưu ngưỡng theo $F_2$ đều đạt **Recall = 100% (`FN = 0`)**. Mô hình tuyến tính có điều chuẩn lợi thế rõ rệt khi cỡ mẫu nhỏ vì ít phương sai hơn mô hình cây boosting.

### 5.2. Dataset B · Diabetes Readmission ($N=20.031$, chỉ số chính: Average Precision)

| Mô hình | Average Precision (Chính) | ROC-AUC | Ngưỡng $F_2$ | $F_2$ Score | Recall | Precision | Specificity | Tỷ lệ gắn cờ | Brier Score | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost (Khải)** | **0.2382** | **0.6700** | 0.0757 | **0.4287** | 0.8034 | **0.1496** | **0.4020** | **62.18%** | **0.0971** | 1.863 | 10.592 | 7.120 | 456 |
| **Logistic Regression (Hoàng)** | 0.2202 | 0.6624 | 0.0793 | 0.4225 | 0.7982 | 0.1466 | 0.3915 | 63.04% | 0.0981 | 1.851 | 10.777 | 6.935 | 468 |
| **KNN (Tùng)** | 0.1839 | 0.6107 | 0.0335 | 0.3999 | **0.8672** | 0.1268 | 0.2178 | 79.20% | 0.1014 | 2.011 | 13.854 | 3.858 | 308 |

* **Nhận xét:** Thứ hạng đảo chiều hoàn toàn khi chuyển sang bài toán lớn, mất cân bằng (~11% dương) và nhiều biến danh mục độ phân giải cao (mã ICD-9 `diag_1/2/3`, 36 biến phân loại). **CatBoost** dẫn đầu cả về **Average Precision (`0.2382`)**, ROC-AUC (`0.6700`), $F_2$ (`0.4287`), Brier Score (`0.0971`) và tỷ lệ gắn cờ thấp nhất (`62.18%`). KNN tụt lại rõ rệt (`AP = 0.1839`) do lời nguyền số chiều khi tính khoảng cách Euclidean trên ma trận One-Hot lớn, buộc phải gắn cờ tới `79.20%` bệnh nhân để đạt Recall cao.

---

## 6. Case Study: Hồ sơ có dự đoán bất đồng giữa 3 mô hình

### 6.1. Hồ sơ tiêu biểu trên Dataset A — `sample_id = 212` (Cleveland Heart Disease)

* **Nhãn thật (`y_true`):** `0` (Không có bệnh tim)
* **Thông tin bệnh nhân:** Nam 41 tuổi (`age=41, sex=1`), đau ngực không điển hình (`cp=3`), huyết áp `trestbps=130`, cholesterol `214`, `fbs=0`, `restecg=2`, nhịp tim tối đa `thalach=168`, `exang=0`, `oldpeak=2.0`, `slope=2`, **`ca=0`**, **`thal=3`**.

| Mô hình | Xác suất dự đoán ($P$) | Ngưỡng $F_2$ | Dự đoán (`y_pred`) | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| **KNN (Tùng)** | `0.1568` | `0.1533` | `1` | **Báo nhầm (FP)** |
| **Logistic Regression (Hoàng)** | `0.2002` | `0.1632` | `1` | **Báo nhầm (FP)** |
| **CatBoost (Khải)** | `0.0069` | `0.0092` | `0` | **Đúng (TN)** |

* **Giải thích sự bất đồng:** Bệnh nhân có một số chỉ số điện tâm đồ bất lợi (`oldpeak=2.0`, `slope=2`, `restecg=2`) khiến Logistic Regression (cộng trọng số tuyến tính) và KNN (khoảng cách gần các ca có `oldpeak` cao) đều đẩy xác suất vượt ngưỡng và báo nhầm dương tính. Ngược lại, CatBoost học tương tác phi tuyến cây quyết định, ưu tiên hai chỉ dấu chẩn đoán cốt lõi đều bình thường (`thal=3`, `ca=0`) kết hợp tuổi trẻ (41 tuổi) và nhịp tim tốt (`thalach=168`), nên phân loại chính xác ca âm tính này.

### 6.2. Hồ sơ bổ sung trên Dataset B — `encounter_id = 183776580` (Diabetes Readmission)

* **Nhãn thật (`y_true`):** `1` (Tái nhập viện `<30` ngày)
* **Thông tin lượt nằm viện:** Nam `[50-60)` tuổi, nằm viện 5 ngày, 63 xét nghiệm, 20 thuốc, **`number_inpatient = 1`**, **`A1Cresult = >8`**, mã chẩn đoán tim mạch nặng kèm suy tim (`diag_1 = 414`, `diag_2 = 411`, `diag_3 = 428`), xuất viện về nhà (`discharge_disposition_id = 1`).

| Mô hình | Xác suất dự đoán ($P$) | Ngưỡng $F_2$ | Dự đoán (`y_pred`) | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| **KNN (Tùng)** | `0.0326` | `0.0335` | `0` | **Bỏ sót (FN)** |
| **Logistic Regression (Hoàng)** | `0.0777` | `0.0793` | `0` | **Bỏ sót (FN)** |
| **CatBoost (Khải)** | `0.0997` | `0.0757` | `1` | **Đúng (TP)** |

* **Giải thích sự bất đồng:** Cả KNN và Logistic đều dự đoán xác suất ngay sát dưới ngưỡng nên bỏ sót ca tái nhập viện này. CatBoost nắm bắt tốt tương tác giữa lịch sử nhập viện (`number_inpatient=1`), đường huyết kém kiểm soát (`A1C > 8`) và tổ hợp mã bệnh tim mạch/suy tim (`414/411/428`) để phát hiện chính xác nguy cơ tái nhập viện sớm.

---

## 7. Lệnh chạy tái lập

Từ thư mục gốc dự án:
```powershell
python -m algorithm.CatBoost.run_catboost
python -m benchmark.run_benchmark
```
