import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# 1. Khởi tạo thư mục nếu chưa có
os.makedirs('data', exist_ok=True)
os.makedirs('saved_artifacts', exist_ok=True)

print("Đang đọc dữ liệu gốc...")
# Cần đảm bảo file diabetes_prediction_dataset.csv nằm trong thư mục data/
df = pd.read_csv('data/diabetes_prediction_dataset.csv')

# 2. Xử lý các cột phân loại (Encoding)
# Ánh xạ giới tính
gender_map = {'Female': 0, 'Male': 1, 'Other': 2}
df['gender'] = df['gender'].map(gender_map)

# Ánh xạ tiền sử hút thuốc
smoking_map = {
    'No Info': 0, 'never': 1, 'former': 2, 
    'current': 3, 'not current': 4, 'ever': 5
}
df['smoking_history'] = df['smoking_history'].map(smoking_map)

# Loại bỏ các dòng có giá trị rỗng (nếu có) sau khi map
df = df.dropna()

# 3. Tách đặc trưng (X) và nhãn (y)
X = df.drop('diabetes', axis=1)
y = df['diabetes']

# 4. Chuẩn hóa dữ liệu số (Scaling)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

with open('saved_artifacts/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Đã lưu bộ chuẩn hóa tại saved_artifacts/scaler.pkl")

# 5. Cân bằng dữ liệu với SMOTE
print("Đang cân bằng dữ liệu bằng SMOTE...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

# 6. Chia tập dữ liệu (Train 70%, Val 15%, Test 15%)
X_temp, X_test, y_temp, y_test = train_test_split(X_resampled, y_resampled, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42) # 0.176 của 85% ~ 15%

# Lưu ra các file CSV sạch
train_data = pd.DataFrame(X_train, columns=X.columns)
train_data['diabetes'] = y_train.values
train_data.to_csv('data/train.csv', index=False)

val_data = pd.DataFrame(X_val, columns=X.columns)
val_data['diabetes'] = y_val.values
val_data.to_csv('data/val.csv', index=False)

test_data = pd.DataFrame(X_test, columns=X.columns)
test_data['diabetes'] = y_test.values
test_data.to_csv('data/test.csv', index=False)

print("Đã hoàn tất tiền xử lý và lưu các tập Train/Val/Test vào thư mục data/")