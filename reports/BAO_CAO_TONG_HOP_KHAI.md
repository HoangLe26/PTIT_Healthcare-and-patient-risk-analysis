# BÁO CÁO PHẦN THỰC HIỆN CÁ NHÂN: MÔ HÌNH CATBOOST & HỆ THỐNG ĐÁNH GIÁ (`benchmark/`)

* **Người phụ trách:** **Khải**
* **Mã nguồn chính:**
  * Thuật toán CatBoost: `algorithm/CatBoost/pipeline.py`, `algorithm/CatBoost/run_catboost.py`
  * Module đánh giá & chọn ngưỡng: `benchmark/data_loader.py`, `benchmark/thresholds.py`, `benchmark/evaluation.py`, `benchmark/conformal.py`, `benchmark/reporting.py`
  * Kiểm thử đơn vị: `tests/test_common_modules.py`
* **Thư mục kết quả (Artifacts):** `algorithm/CatBoost/artifacts/heart/` và `algorithm/CatBoost/artifacts/readmission/`

---

## 1. Luồng xử lý code trong Pipeline (`algorithm/CatBoost/pipeline.py`)

Pipeline được thiết kế khép kín theo **6 bước tuần tự**, đảm bảo chống rò rỉ dữ liệu (*data leakage*) từ khâu nạp dữ liệu đến đánh giá trên tập test:

```text
[1. Nạp dữ liệu & Chia 4 tập] -> [2. Tiền xử lý trong fold] -> [3. Grid Search CV & Refit]
              |                                                            |
              v                                                            v
[6. Đánh giá Test & Xuất Artifacts] <- [5. Hiệu chuẩn Conformal] <- [4. Chọn ngưỡng F2]
```

### Bước 1 — Nạp dữ liệu chuẩn (`benchmark/data_loader.py`)
* Sử dụng `load_heart_data()` và `load_readmission_data()`, đọc CSV bằng `keep_default_na=False, na_values=[""]` để **bảo toàn chuỗi `'None'`** (mang ý nghĩa "chưa xét nghiệm" trong `A1Cresult` và `max_glu_serum`, không bị Pandas biến nhầm thành `NaN`).
* Danh sách đặc trưng hợp lệ được lấy trực tiếp từ `data/metadata/*_feature_availability.csv`:
  * **Heart Disease:** 13 đặc trưng (5 biến số, 8 biến phân loại).
  * **Diabetes Readmission:** 44 đặc trưng (8 biến số, 36 biến phân loại).
* Tách dữ liệu theo 4 tập khóa sẵn trong `data/splits/*.json`: **`fit`**, **`threshold`**, **`calibration`**, **`test`**.
* Trên Diabetes, chạy lệnh `assert` xác minh giao tập `patient_nbr` giữa `fit`, `calibration`, `test` và giữa các fold CV bằng rỗng.

### Bước 2 — Tiền xử lý không rò rỉ (`fit_preprocessor` & `transform_features`)
* **Biến số:** Hàm `fit_preprocessor()` chỉ học giá trị trung vị (`median`) **trên tập huấn luyện của từng fold** (hoặc tập `fit` khi refit cuối), sau đó mới điền vào validation/test qua `transform_features()`.
* **Biến phân loại:** Giá trị thiếu/rỗng được mã hóa riêng thành chuỗi `'__missing__'`, ép kiểu `str` và truyền trực tiếp vào `cat_features` của `catboost.Pool`. CatBoost tự xử lý bằng cơ chế *Ordered Target Statistics* nên không cần One-Hot Encoding.

### Bước 3 — Cross-Validation chọn siêu tham số & Refit mô hình cuối
* Đọc danh sách fold cố định từ `data/splits/heart_cv.csv` (5-fold Stratified) và `data/splits/readmission_cv.csv` (3-fold Group theo `patient_nbr`).
* Chạy lưới siêu tham số, lưu toàn bộ điểm Train và CV vào `cv_results.csv`, chọn cấu hình thắng cuộc theo quy tắc hòa điểm rồi **refit mô hình cuối trên toàn bộ tập `fit`**.

### Bước 4 — Chọn ngưỡng cắt tối ưu $F_2$ (`benchmark/thresholds.py`)
* Dùng mô hình đã refit dự đoán xác suất trên tập `threshold`.
* Gọi `find_optimal_f2_threshold(y_thresh, thresh_probs)` quét toàn bộ các mức xác suất phân biệt để tìm ngưỡng $t^*$ tối đa hóa:
  $$F_2 = \frac{5 \cdot TP}{5 \cdot TP + 4 \cdot FN + FP}$$
* Dự đoán dương khi $P(y=1) \ge t^*$. Lưu đường cong quét ngưỡng vào `threshold_curve.csv`.

### Bước 5 — Hiệu chuẩn Split Conformal Prediction (`benchmark/conformal.py`)
* Dự đoán xác suất trên tập `calibration` (trên Diabetes đọc đúng danh sách 1 lượt có `encounter_id` nhỏ nhất mỗi bệnh nhân từ `data/splits/readmission_conformal.csv`).
* Gọi `calibrate(y_cal, p_cal, level)` với 2 mức tin cậy **90%** và **95%**:
  * Tính điểm sai lệch $s = 1 - P(\text{nhãn thật})$, sắp xếp tăng dần.
  * Lấy ngưỡng $q$ tại hạng $\lceil (n + 1) \times \text{level} \rceil$ (nếu vượt $n$ thì $q = +\infty$).
* Lưu toàn bộ tham số, ngưỡng $F_2$ và ngưỡng $q_{90}, q_{95}$ vào `pretest_freeze.json` trước khi đánh giá tập test.

### Bước 6 — Đánh giá tập Test, gắn Nhãn phân vân & Xuất Artifacts (`benchmark/evaluation.py`)
* Chạy `compute_binary_metrics()` tính 14 chỉ số và ma trận nhầm lẫn (`TP, FP, TN, FN`).
* Chạy `assign_conformal_prediction_labels()` trên xác suất test ở 2 mức 90% và 95% để gán nhãn đầu ra:
  * Tập `{0}` $\rightarrow$ **`0`** (Chắc chắn âm tính).
  * Tập `{1}` $\rightarrow$ **`1`** (Chắc chắn dương tính).
  * Tập `{0, 1}` $\rightarrow$ **`Phân vân`** (Ca mập mờ nằm trong vùng $[1 - q, q]$, cần bác sĩ xem xét thêm).
  * Tập `{}` $\rightarrow$ **`Rỗng`** (Ca dị biệt ngoài phân phối).
* Xuất đầy đủ artifact: `test_predictions.csv`, `conformal_results.csv`, `conformal_4rows_for_hoang.csv`, `feature_importance.csv`, `extreme_errors.csv` (1 ca FN và 1 ca FP sai nặng nhất) và `run_summary.json`.

---

## 2. Quy định siêu tham số & Quy tắc lựa chọn

| Hạng mục | Dataset A · Cleveland Heart Disease | Dataset B · Diabetes Readmission |
| :--- | :--- | :--- |
| **Kích thước 4 tập** | `fit=169`, `threshold=37`, `calib=36`, `test=61` | `fit=59.372`, `threshold=9.854`, `calib=10.083`, `test=20.031` |
| **Cơ chế CV** | 5-fold Stratified (`heart_cv.csv`) | 3-fold Group theo `patient_nbr` (`readmission_cv.csv`) |
| **Chỉ số chọn mô hình** | **ROC-AUC** trung bình qua các fold | **Average Precision (AP)** trung bình qua các fold |
| **Lưới tham số (Grid)** | `depth ∈ {4, 6}`<br>`learning_rate ∈ {0.03, 0.1}`<br>`l2_leaf_reg ∈ {1, 5}` *(8 cấu hình)* | `depth ∈ {4, 6}`<br>`learning_rate ∈ {0.05, 0.1}`<br>`l2_leaf_reg = 3` *(4 cấu hình)* |
| **Hòa điểm CV (Tie-breaker)** | Lệch $\le 10^{-5}$ → ưu tiên `depth` nhỏ hơn, sau đó `l2_leaf_reg` lớn hơn | Lệch $\le 10^{-5}$ → ưu tiên `depth` nhỏ hơn |
| **Hòa điểm ngưỡng $F_2$** | Lệch $\le 10^{-9}$ → **chọn ngưỡng cao hơn** (giảm FP) | Lệch $\le 10^{-9}$ → **chọn ngưỡng cao hơn** (giảm FP) |
| **Dừng sớm trong CV** | `iterations = 300`, `early_stopping_rounds = 30` | `iterations = 250`, `early_stopping_rounds = 25` |
| **Refit mô hình cuối** | `iterations = 300`, **không early stopping**, `random_seed = 42` | `iterations = 300`, **không early stopping**, `random_seed = 42` |
| **Trọng số lớp & Xác suất** | Mặc định (xác suất gốc, không dùng `class_weight`) | Mặc định (xác suất gốc, không dùng `class_weight`) |

**Ảnh hưởng của dừng sớm và số vòng huấn luyện cuối:**
* Trong CV, dừng sớm giúp tránh quá khớp trên validation fold và giảm thời gian huấn luyện trên tập lớn Readmission.
* Khi refit trên toàn bộ `fit`, cố định `iterations = 300` không early stopping nhằm giữ nguyên 100% mẫu `fit` và tránh chạm vào `threshold`/`calibration`. Trên **Heart** (chỉ 169 mẫu `fit`), 300 vòng với `depth=6, lr=0.1` khiến xác suất phân cực sát 0 và 1 (Train ROC-AUC `0.9967` vs CV `0.9129`), kéo ngưỡng $F_2$ xuống rất thấp (`0.0092`). Trên **Readmission** (59.372 mẫu `fit`), 300 vòng hội tụ ổn định và cho xác suất hiệu chuẩn tốt (`Brier Score = 0.0971`).

---

## 3. Kết quả thực nghiệm của CatBoost

### 3.1. Dataset A · Cleveland Heart Disease ($N_{\text{test}} = 61$, 28 dương / 33 âm)

**Kết quả 5-fold Cross-Validation (8 cấu hình):**

| `depth` | `learning_rate` | `l2_leaf_reg` | Mean Train ROC-AUC | Mean CV ROC-AUC | Std CV ROC-AUC | Kết quả chọn |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 0.03 | 1 | 0.9864 | 0.9059 | 0.0241 | |
| 4 | 0.10 | 1 | 0.9856 | 0.9102 | 0.0310 | |
| 4 | 0.03 | 5 | 0.9888 | 0.9052 | 0.0169 | |
| 4 | 0.10 | 5 | 0.9890 | 0.9069 | 0.0218 | |
| 6 | 0.03 | 1 | 0.9964 | 0.9012 | 0.0170 | |
| 6 | 0.10 | 1 | 0.9961 | 0.8953 | 0.0280 | |
| 6 | 0.03 | 5 | 0.9946 | 0.9117 | 0.0207 | |
| **6** | **0.10** | **5** | **0.9967** | **0.9129** | **0.0252** | **Đã chọn** |

**Kết quả đánh giá trên tập Test (`CatBoost_d6_lr0.1_l2_5`, thời gian chạy `91.21s`):**

| Chỉ số | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| **ROC-AUC (Chỉ số chính)** | **0.9329** | Khả năng phân biệt bệnh tim cao |
| **Average Precision (AP)** | **0.9268** | |
| **Ngưỡng cắt $F_2$** | **0.0092** | Chốt độc lập trên tập `threshold` |
| **$F_2$ Score** | **0.8589** | |
| **Recall / Sensitivity** | **1.0000 (100%)** | Bắt trúng toàn bộ 28/28 ca bệnh tim |
| **Specificity** | 0.3030 | 10/33 ca âm tính đúng |
| **Precision** | 0.5490 | 28/51 ca dự đoán dương đúng |
| **Brier Score** | **0.1103** | |
| **Ma trận nhầm lẫn** | **TP = 28, FP = 23, TN = 10, FN = 0** | **Không bỏ sót ca bệnh nào** |

* **Top 5 đặc trưng quan trọng:** `thal` (16.55%), `ca` (14.39%), `cp` (12.02%), `age` (10.20%), `chol` (9.98%).
* **Phân tích lỗi cực biên (`artifacts/heart/extreme_errors.csv`):**
  * **Ca bỏ sót (FN):** **0 ca**.
  * **Ca báo nhầm nặng nhất (FP) — `sample_id = 92`:** Nhãn thật `0`, xác suất $P = 0.9838$ (Conformal 95% gắn **`Phân vân`**). Bệnh nhân nam 62 tuổi mang đồng thời 2 chỉ dấu nguy cơ mạnh nhất là `thal = 7.0` và `ca = 3.0`, kèm `oldpeak = 1.8`, `slope = 2.0`, `chol = 231` nên hồ sơ trùng khớp nhóm dương tính nặng.

---

### 3.2. Dataset B · Diabetes Readmission ($N_{\text{test}} = 20.031$, 2.319 dương / 17.712 âm)

**Kết quả 3-fold Group Cross-Validation (4 cấu hình):**

| `depth` | `learning_rate` | `l2_leaf_reg` | Mean Train AP | Mean CV AP | Std CV AP | Kết quả chọn |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 0.05 | 3 | 0.2739 | 0.2226 | 0.0077 | |
| 4 | 0.10 | 3 | 0.2867 | 0.2220 | 0.0075 | |
| 6 | 0.05 | 3 | 0.2857 | 0.2221 | 0.0078 | |
| **6** | **0.10** | **3** | **0.3053** | **0.2247** | **0.0069** | **Đã chọn** |

**Kết quả đánh giá trên tập Test (`CatBoost_d6_lr0.1_l2_3`, thời gian chạy `250.66s`):**

| Chỉ số | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| **Average Precision (Chỉ số chính)** | **0.2382** | Cao hơn gấp đôi tỷ lệ dương nền (~11.58%) |
| **ROC-AUC** | **0.6700** | |
| **Ngưỡng cắt $F_2$** | **0.0757** | Chốt độc lập trên tập `threshold` |
| **$F_2$ Score** | **0.4287** | |
| **Recall / Sensitivity** | **0.8034 (80.34%)** | Bắt trúng 1.863/2.319 ca tái nhập viện sớm |
| **Precision** | 0.1496 | |
| **Specificity** | 0.4020 | |
| **Tỷ lệ gắn cờ (Flagged Rate)** | **62.18%** | Tỷ lệ lượt xuất viện được đưa vào diện theo dõi |
| **Brier Score** | **0.0971** | Sai số xác suất thấp, hiệu chuẩn tốt |
| **Ma trận nhầm lẫn** | **TP = 1.863, FP = 10.592, TN = 7.120, FN = 456** | |

* **Top 5 đặc trưng quan trọng:** `number_inpatient` (23.27%), `discharge_disposition_id` (12.28%), `diag_1` (7.58%), `diag_2` (5.29%), `diag_3` (4.25%).
* **Phân tích lỗi cực biên (`artifacts/readmission/extreme_errors.csv`):**
  * **Ca bỏ sót nặng nhất (FN) — `encounter_id = 18298074`:** Nhãn thật `1`, xác suất $P = 0.0225$. Bệnh nhi nam `[0-10)` tuổi, nằm viện 2 ngày, chỉ có 1 chẩn đoán (`250.01`), xuất viện về nhà bình thường (`discharge_disposition_id = 1`) và không có tiền sử nhập viện nội trú/cấp cứu năm trước (`number_inpatient = 0, number_emergency = 0`).
  * **Ca báo nhầm nặng nhất (FP) — `encounter_id = 257757342`:** Nhãn thật `0`, xác suất $P = 0.7581$ (Conformal 95% gắn **`Phân vân`**). Bệnh nhân nữ `[20-30)` tuổi có tới **11 lượt nhập viện nội trú**, **5 lượt cấp cứu**, giảm liều insulin và tự ý bỏ viện (`discharge_disposition_id = 7`, *Left AMA*).

---

### 3.3. Kết quả Split Conformal Prediction & Nhãn phân vân của CatBoost

| Bộ dữ liệu | Cấu hình | Mức tin cậy | Ngưỡng $q$ | `n_cal` | `n_test` | Độ bao phủ thực tế | Đơn nhãn (0/1) | **Nhãn phân vân** ({0, 1}) | Tập rỗng ({}) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Heart Disease** | `CatBoost_d6_lr0.1_l2_5` | 90% | 0.9788 | 36 | 61 | **96.72%** | 44.26% | 55.74% | 0.00% |
| **Heart Disease** | `CatBoost_d6_lr0.1_l2_5` | 95% | 0.9995 | 36 | 61 | **100.00%** | 1.64% | 98.36% | 0.00% |
| **Readmission** | `CatBoost_d6_lr0.1_l2_3` | 90% | 0.3397 | 7.024 | 13.951 | **90.65%** | **99.30%** | 0.00% | 0.70% |
| **Readmission** | `CatBoost_d6_lr0.1_l2_3` | 95% | 0.8988 | 7.024 | 13.951 | **95.02%** | **72.33%** | **27.67%** | 0.00% |

* Độ bao phủ thực tế của CatBoost đều đạt hoặc vượt mức mục tiêu (90% và 95%) trên cả hai bộ dữ liệu.
* Trên Readmission mức 95%, mô hình chốt được đơn nhãn cho **72.33%** bệnh nhân và gắn **`Phân vân`** cho **27.67%** ca khó để duy trì độ bao phủ thực tế **95.02%**.

---

## 4. Kết quả kiểm thử module đánh giá & Lệnh tái lập

* **Unit tests (`tests/test_common_modules.py`):** Đã kiểm thử thành công 100% (`Ran 5 tests in 0.004s - OK`) cho hàm quét ngưỡng $F_2$, quy tắc hòa điểm chọn ngưỡng cao hơn, tính 14 chỉ số phân loại, gán nhãn phân vân Conformal và định dạng bảng dự đoán test.
* **Lệnh chạy tái lập toàn bộ phần CatBoost:**
  ```powershell
  & "D:\Project\venv1\Scripts\python.exe" -m algorithm.CatBoost.run_catboost
  & "D:\Project\venv1\Scripts\python.exe" -m unittest tests/test_common_modules.py
  ```
