# 🩸 Phân Loại Tế Bào Máu Ngoại Vi Bằng Học Sâu (Deep Learning)

Dự án áp dụng và so sánh các kiến trúc mạng nơ-ron tích chập (CNN) từ cơ bản đến hiện đại để phân loại chính xác **11 loại tế bào máu ngoại vi** từ bộ dữ liệu hình ảnh y khoa lớn. Các mô hình được đánh giá bao gồm **LeNet**, **VGG16**, **ResNet50** và **DenseNet121**.

---

## 📊 1. Bộ Dữ Liệu (Dataset Overview)

Tập dữ liệu tế bào máu ngoại vi bao gồm tổng cộng **25,431 hình ảnh** được chia thành **11 lớp** đại diện cho các trạng thái phát triển và chủng loại khác nhau của tế bào máu:

*   **BA** (Basophil) - Bạch cầu ưa kiềm
*   **BNE** (Band Neutrophil) - Bạch cầu đũa
*   **EO** (Eosinophil) - Bạch cầu ưa axit
*   **ERB** (Erythroblast) - Tế bào tiền hồng cầu
*   **LY** (Lymphocyte) - Bạch cầu lympho
*   **MMY** (Metamyelocyte) - Hậu tủy bào
*   **MO** (Monocyte) - Bạch cầu đơn nhân
*   **MY** (Myelocyte) - Tủy bào
*   **PLT** (Platelet) - Tiểu cầu
*   **PMY** (Promyelocyte) - Tiền tủy bào
*   **SNE** (Segmented Neutrophil) - Bạch cầu múi (hạt trung tính đoạn)

### 📈 Thống Kê Số Lượng Mẫu

| Lớp Tế Bào | Tập Train | Tập Validate | Tập Test | Tổng Số Mẫu |
| :--- | :---: | :---: | :---: | :---: |
| **BA** | 899 | 112 | 112 | 1,123 |
| **BNE** | 2,897 | 362 | 362 | 3,621 |
| **EO** | 2,351 | 293 | 293 | 2,937 |
| **ERB** | 1,081 | 135 | 135 | 1,351 |
| **LY** | 962 | 120 | 120 | 1,202 |
| **MMY** | 2,407 | 300 | 300 | 3,007 |
| **MO** | 1,080 | 135 | 135 | 1,350 |
| **MY** | 2,508 | 313 | 313 | 3,134 |
| **PLT** | 1,744 | 217 | 217 | 2,178 |
| **PMY** | 2,409 | 301 | 301 | 3,011 |
| **SNE** | 2,896 | 362 | 362 | 3,620 |
| **TỔNG CỘNG** | **20,131** | **2,650** | **2,650** | **25,431** |

### Trực Quan Hóa Khám Phá Dữ Liệu (EDA)

Dưới đây là biểu đồ phân phối dữ liệu và phân tích đặc trưng hình thái được tạo ra trong quá trình Phân tích Khám phá Dữ liệu (EDA):

![Phân bố mẫu tế bào máu](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/dataset_distribution.png)
*Hình 1: Biểu đồ phân phối số lượng mẫu trên các tập dữ liệu Train, Validate và Test.*

![Hình ảnh trung bình từng lớp](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/mean_class_images.png)
*Hình 2: Trực quan hình ảnh trung bình (Mean Image) của từng lớp thể hiện nét đặc trưng hình thái học.*

---

## 🏗️ 2. Các Kiến Trúc Mô Hình Thử Nghiệm

Dự án triển khai và thử nghiệm 4 kiến trúc CNN với các đặc tính tính toán khác nhau để so sánh hiệu năng:

1.  **LeNet (Native CNN)**: Kiến trúc CNN cổ điển siêu nhẹ, được thiết kế chạy trên kích thước ảnh thu nhỏ **64x64**, huấn luyện từ đầu (Scratch).
2.  **VGG16 (Transfer Learning)**: Mạng CNN sâu cổ điển tích hợp cơ chế đóng băng đặc trưng mạng xương sống (frozen base) pre-trained trên ImageNet, phân loại ở ảnh **224x224**.
3.  **ResNet50 (Transfer Learning)**: Mạng nơ-ron tích chập 50 lớp sử dụng kết nối tắt (Residual Connections) đột phá, giúp loại bỏ hiện tượng tiêu biến đạo hàm.
4.  **DenseNet121 (Transfer Learning)**: Kiến trúc kết nối dày đặc (Dense Connections), nơi mọi lớp được nối trực tiếp với tất cả các lớp phía sau, tối đa hóa dòng thông tin đặc trưng.

---

## 🏆 3. Kết Quả Huấn Luyện & So Sánh Hiệu Năng

Sau khi chạy huấn luyện, kiểm thử và đánh giá độc lập trên tập **Test set** (gồm 2,650 mẫu hoàn toàn mới), kết quả đạt được như sau:

### 📊 Bảng So Sánh Tổng Hợp

| Mô Hình | Kích Thước Ảnh | Accuracy (%) | Precision Macro (%) | Recall Macro (%) | F1-Score Macro (%) | Số lượng tham số (M) | Thời gian huấn luyện (s) | Thời gian suy luận / mẫu (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🚀 **ResNet50** | 224x224 | **94.72%** | **95.85%** | **95.91%** | **95.79%** | 24.12 M | 4277.76 s (~71.3m) | 0.008101 s |
| 💎 **DenseNet121** | 224x224 | **94.49%** | **95.67%** | **95.37%** | **95.46%** | 7.30 M | 4485.10 s (~74.8m) | 0.015889 s |
| 🎯 **VGG16** | 224x224 | **90.04%** | **91.17%** | **90.75%** | **90.62%** | 14.85 M | 3285.74 s (~54.8m) | 0.008985 s |
| ⚡ **LeNet** | 64x64 | **73.02%** | **75.80%** | **78.03%** | **75.27%** | 0.39 M | 1552.06 s (~25.9m) | **0.003024 s** |

### 🔍 Phân Tích & Nhận Xét
*   **Độ chính xác cao nhất**: **ResNet50** dẫn đầu với độ chính xác **94.72%** và chỉ số F1-Score vượt trội (**95.79%**). Các lớp tế bào khó nhận diện như hồng cầu non (`ERB`), bạch cầu lympho (`LY`), và tiểu cầu (`PLT`) đạt độ chính xác gần như tuyệt đối (F1-score từ 98.8% - 100%).
*   **Hiệu quả tài nguyên tối ưu nhất**: **DenseNet121** là điểm sáng lớn của dự án. Mô hình bám sát ResNet50 với độ chính xác cực kỳ cao **94.49%** (chênh lệch chưa đầy 0.23%), nhưng chỉ sử dụng lượng tham số bằng **30%** so với ResNet50 (7.3M so với 24.1M params). Đây là sự lựa chọn tối ưu để triển khai thực tế trên các thiết bị y tế có giới hạn phần cứng.
*   **Tốc độ suy luận nhanh nhất**: **LeNet** với cấu trúc nhỏ gọn và kích thước đầu vào thấp mang lại tốc độ suy luận nhanh nhất (chỉ **3.02 ms** cho mỗi mẫu ảnh). Tuy nhiên, độ chính xác bị giới hạn ở mức **73.02%** do mô hình không đủ sâu để học các chi tiết hình thái phức tạp của các loại bạch cầu non và trưởng thành khác nhau.

---

## 📈 4. Trực Quan Hóa Quá Trình Hội Tụ & Ma Trận Nhầm Lẫn

Dưới đây là chi tiết về đồ thị chuyển đổi Convergence (Loss & Accuracy) và ma trận nhầm lẫn (Confusion Matrix) của các mô hình trên tập Test:

### 💎 DenseNet121 (Mô hình Cân Bằng Tốt Nhất)
| Đồ thị Hội tụ (Accuracy & Loss) | Ma Trận Nhầm Lẫn (Confusion Matrix) |
| :---: | :---: |
| ![DenseNet Accuracy & Loss](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/DenseNet/accurracy.png) <br> ![DenseNet Loss](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/DenseNet/loss.png) | ![DenseNet Confusion Matrix](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/DenseNet/confusion_matrix.png) |

---

### 🚀 ResNet50 (Mô hình Chính Xác Nhất)
| Đồ thị Hội tụ (Accuracy & Loss) | Ma Trận Nhầm Lẫn (Confusion Matrix) |
| :---: | :---: |
| ![ResNet Accuracy](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/RESNET/accuracy.png) <br> ![ResNet Loss](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/RESNET/loss.png) | ![ResNet Confusion Matrix](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/RESNET/confusion_matrix.png) |

---

### 🎯 VGG16
| Đồ thị Hội tụ (Accuracy & Loss) | Ma Trận Nhầm Lẫn (Confusion Matrix) |
| :---: | :---: |
| ![VGG16 Accuracy](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/VGG16/version1/accuracy.png) <br> ![VGG16 Loss](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/VGG16/version1/loss.png) | ![VGG16 Confusion Matrix](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/VGG16/version1/confusion_matrix.png) |

---

### ⚡ LeNet
| Đồ thị Hội tụ (Accuracy & Loss) | Ma Trận Nhầm Lẫn (Confusion Matrix) |
| :---: | :---: |
| ![LeNet Accuracy](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/LENET/accuracy.png) <br> ![LeNet Loss](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/LENET/loss.png) | ![LeNet Confusion Matrix](file:///d:/WORKSPACE/MachineLearning/deep-learning-blood-cell/results/LENET/confusion_matrix.png) |

---

## 📂 5. Cấu Trúc Mã Nguồn Dự Án (Project Structure)

Mã nguồn của dự án được cấu trúc rõ ràng, phục vụ cho việc mở rộng huấn luyện và kiểm thử dễ dàng:

```bash
├── dataset/                     # Thư mục chứa dữ liệu tế bào máu (Được bỏ qua khi push lên Git)
│   ├── Train/                   # Chứa dữ liệu huấn luyện chia theo 11 lớp
│   ├── Validate/                # Chứa dữ liệu kiểm thử hội tụ
│   └── Test/                    # Chứa dữ liệu đánh giá mô hình độc lập
├── models/                      # Thư mục lưu mã định nghĩa mạng và file trọng số lớn
│   ├── densenet.py              # Định nghĩa mạng DenseNet
│   ├── resnet.py                # Định nghĩa mạng ResNet
│   ├── vgg.py                   # Định nghĩa mạng VGG
│   └── alexnet.h5               # File trọng số nặng (Bị ignore trên Git)
├── results/                     # Lưu trữ toàn bộ kết quả biểu đồ và báo cáo đánh giá
│   ├── DenseNet/                # Báo cáo và đồ thị của DenseNet121
│   ├── RESNET/                  # Báo cáo và đồ thị của ResNet50
│   ├── VGG16/                   # Báo cáo và đồ thị của VGG16
│   └── LENET/                   # Báo cáo và đồ thị của LeNet
├── src/                         # Thư mục chứa mã nguồn triển khai chính
│   ├── config.py                # File cấu hình tập trung tất cả siêu tham số (Hyperparameters)
│   ├── builder.py               # Module tự động xây dựng kiến trúc mô hình đã chọn
│   ├── utils.py                 # Module chứa hàm tiện ích (Vẽ đồ thị, tính toán metrics, lưu báo cáo)
│   └── main.py                  # Entry point chính chạy toàn bộ quá trình: Load -> Train -> Evaluate -> Predict
├── .gitignore                   # Cấu hình bỏ qua tệp tin rác, tệp tin nặng (>100MB) và dataset
├── dataset_exploration.ipynb    # Jupyter Notebook thực hiện phân tích khám phá dữ liệu (EDA) trực quan
└── README.md                    # File mô tả và báo cáo dự án (Tài liệu hiện tại)
```

---

## 🚀 6. Hướng Dẫn Sử Dụng & Huấn Luyện

### Bước 1: Cài đặt thư viện yêu cầu
Cài đặt các thư viện cần thiết sử dụng pip:
```bash
pip install tensorflow keras numpy scikit-learn matplotlib seaborn pillow pandas
```

### Bước 2: Chuẩn bị dữ liệu
Đặt thư mục dữ liệu tế bào máu vào thư mục gốc của dự án theo cấu trúc:
```text
dataset/
  ├── Train/
  ├── Validate/
  └── Test/
```

### Bước 3: Thay đổi cấu hình huấn luyện
Bạn có thể dễ dàng thay đổi cấu hình mô hình (ví dụ chọn mô hình chạy, kích thước batch, learning rate, epoch) trong file `src/config.py`.

### Bước 4: Chạy huấn luyện và đánh giá
Chạy file entry point `src/main.py` để thực hiện quá trình tiền xử lý, huấn luyện và lưu báo cáo kết quả hoàn chỉnh một cách tự động:
```bash
python src/main.py
```
Toàn bộ đồ thị chuyển đổi độ chính xác, ma trận nhầm lẫn và file báo cáo chi tiết `report.txt` sẽ tự động được lưu trong thư mục `results/<ModelName>`.
