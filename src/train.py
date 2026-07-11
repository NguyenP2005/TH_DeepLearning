import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from models import DiabetesANN

# 1. Đọc dữ liệu Train và Validation
train_df = pd.read_csv('data/train.csv')
val_df = pd.read_csv('data/val.csv')

X_train = torch.tensor(train_df.drop('diabetes', axis=1).values, dtype=torch.float32)
y_train = torch.tensor(train_df['diabetes'].values, dtype=torch.float32).view(-1, 1)

X_val = torch.tensor(val_df.drop('diabetes', axis=1).values, dtype=torch.float32)
y_val = torch.tensor(val_df['diabetes'].values, dtype=torch.float32).view(-1, 1)

# 2. Khởi tạo mô hình, Loss và Optimizer
input_size = X_train.shape[1] # Bằng 8
model = DiabetesANN(input_size)
criterion = nn.BCELoss() # Binary Cross Entropy cho bài toán nhị phân
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 3. Vòng lặp huấn luyện
epochs = 100
best_val_loss = float('inf')

print("Bắt đầu huấn luyện mô hình...")
for epoch in range(epochs):
    # Train mode
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    
    # Validation mode
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val)
        val_loss = criterion(val_outputs, y_val)
        
        # Tính Accuracy trên tập Validation
        predicted = val_outputs.round()
        correct = (predicted == y_val).sum().item()
        accuracy = correct / y_val.size(0)

    # Lưu model tốt nhất
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'saved_artifacts/best_model.pth')

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}, Val Acc: {accuracy:.4f}')

print("Huấn luyện xong! Mô hình tốt nhất đã được lưu tại saved_artifacts/best_model.pth")