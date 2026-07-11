import os
import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from src.models import DiabetesANN

# 1. Tạo thư mục lưu biểu đồ nếu chưa có
os.makedirs('reports/charts', exist_ok=True)

# 2. Đọc dữ liệu tập Test
test_df = pd.read_csv('data/test.csv')
X_test = torch.tensor(test_df.drop('diabetes', axis=1).values, dtype=torch.float32)
y_test = test_df['diabetes'].values

# 3. Tải mô hình đã được huấn luyện tốt nhất
model = DiabetesANN(input_size=8)
model.load_state_dict(torch.load('saved_artifacts/best_model.pth'))
model.eval()

# 4. Dự đoán kết quả (Lấy cả xác suất và nhãn)
with torch.no_grad():
    outputs = model(X_test)
    y_prob = outputs.numpy().flatten()      # Xác suất (Dùng cho đường cong ROC)
    y_pred = outputs.round().numpy().flatten() # Nhãn dự đoán 0 hoặc 1

# ==========================================
# PHẦN 1: TÍNH TOÁN CÁC ĐỘ ĐO (METRICS)
# ==========================================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("----- KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH -----")
print(f"Độ chính xác (Accuracy):  {accuracy * 100:.2f}%")
print(f"Độ chính xác (Precision): {precision * 100:.2f}%")
print(f"Độ phủ (Recall):          {recall * 100:.2f}%")
print(f"Điểm F1 (F1-Score):       {f1 * 100:.2f}%")
print("------------------------------------")

# Định dạng chung cho biểu đồ
plt.style.use('seaborn-v0_8-whitegrid')

# ==========================================
# BIỂU ĐỒ 1: MA TRẬN NHẦM LẪN (CONFUSION MATRIX)
# ==========================================
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['An toàn (0)', 'Nguy cơ (1)'], 
            yticklabels=['An toàn (0)', 'Nguy cơ (1)'],
            annot_kws={"size": 16})

plt.title('Ma Trận Nhầm Lẫn (Confusion Matrix)', fontsize=16, pad=15)
plt.xlabel('Dự Đoán', fontsize=12, fontweight='bold')
plt.ylabel('Thực Tế', fontsize=12, fontweight='bold')

cm_path = 'reports/charts/1_confusion_matrix.png'
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# BIỂU ĐỒ 2: ĐƯỜNG CONG ROC & CHỈ SỐ AUC
# ==========================================
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Đường cơ sở (Random)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Tỷ lệ Dương tính Giả (False Positive Rate)', fontsize=12)
plt.ylabel('Tỷ lệ Dương tính Thật (True Positive Rate)', fontsize=12)
plt.title('Đường Cong Đặc Trưng Hoạt Động (ROC Curve)', fontsize=16, pad=15)
plt.legend(loc="lower right", fontsize=12)

roc_path = 'reports/charts/2_roc_curve.png'
plt.savefig(roc_path, dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# BIỂU ĐỒ 3: SO SÁNH CÁC CHỈ SỐ ĐÁNH GIÁ
# ==========================================
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
metrics_values = [accuracy, precision, recall, f1]
colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2']

plt.figure(figsize=(8, 5))
bars = plt.bar(metrics_names, metrics_values, color=colors, width=0.6)

# Thêm số % lên trên từng cột
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, 
             f'{yval*100:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.ylim(0, 1.1)
plt.title('So Sánh Các Chỉ Số Hiệu Suất Của Mô Hình', fontsize=16, pad=15)
plt.ylabel('Giá trị', fontsize=12)

bar_path = 'reports/charts/3_metrics_bar_chart.png'
plt.savefig(bar_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Đã lưu thành công 3 biểu đồ chất lượng cao vào thư mục 'reports/charts/':")
print(f"1. {cm_path}")
print(f"2. {roc_path}")
print(f"3. {bar_path}")