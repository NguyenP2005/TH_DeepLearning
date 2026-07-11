import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Khởi tạo thư mục lưu ảnh
os.makedirs('reports/charts', exist_ok=True)

# Đọc dữ liệu gốc
print("Đang đọc dữ liệu gốc để phân tích EDA...")
df = pd.read_csv('data/diabetes_prediction_dataset.csv')

# Thiết lập phong cách biểu đồ chung
plt.style.use('seaborn-v0_8-whitegrid')

# ==========================================
# BIỂU ĐỒ 1: KIỂM TRA TỶ LỆ NHÃN (CLASS IMBALANCE)
# ==========================================
plt.figure(figsize=(6, 6))
# Đếm số lượng nhãn 0 và 1
counts = df['diabetes'].value_counts()
plt.pie(counts, labels=['Khỏe mạnh (0)', 'Tiểu đường (1)'], autopct='%1.1f%%', 
        colors=['#2ecc71', '#e74c3c'], startangle=90, textprops={'fontsize': 14})
plt.title('Tỷ Lệ Mắc Bệnh Tiểu Đường Trong Dữ Liệu Gốc', fontsize=16, pad=15)
plt.savefig('reports/charts/eda_1_class_imbalance.png', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# BIỂU ĐỒ 2: PHÂN PHỐI ĐỘ TUỔI VÀ CHỈ SỐ BMI
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Đồ thị 1: Phân phối tuổi
sns.histplot(data=df, x='age', hue='diabetes', kde=True, bins=30, ax=axes[0], palette=['#3498db', '#e74c3c'])
axes[0].set_title('Phân Phối Độ Tuổi Theo Tình Trạng Bệnh', fontsize=14)
axes[0].set_xlabel('Tuổi')
axes[0].set_ylabel('Số lượng')

# Đồ thị 2: Phân phối BMI
sns.histplot(data=df, x='bmi', hue='diabetes', kde=True, bins=30, ax=axes[1], palette=['#3498db', '#e74c3c'])
axes[1].set_title('Phân Phối Chỉ Số BMI Theo Tình Trạng Bệnh', fontsize=14)
axes[1].set_xlabel('Chỉ số BMI')
axes[1].set_ylabel('Số lượng')

plt.tight_layout()
plt.savefig('reports/charts/eda_2_distributions.png', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# BIỂU ĐỒ 3: MA TRẬN TƯƠNG QUAN (CORRELATION HEATMAP)
# ==========================================
# Chỉ lấy các cột dữ liệu số để tính tương quan
numeric_df = df.select_dtypes(include=['float64', 'int64'])

plt.figure(figsize=(10, 8))
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            linewidths=0.5, annot_kws={"size": 12})
plt.title('Ma Trận Tương Quan Giữa Các Đặc Trưng', fontsize=16, pad=15)
plt.xticks(rotation=45, ha='right')
plt.savefig('reports/charts/eda_3_correlation.png', dpi=300, bbox_inches='tight')
plt.close()

print("Hoàn tất! Đã lưu 3 biểu đồ EDA vào thư mục 'reports/charts/'.")