"""
训练CNN模型并保存权重
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import CNN


class DigitDataset(Dataset):
    def __init__(self, csv_file, is_train=True):
        self.data = pd.read_csv(csv_file)
        self.is_train = is_train
        
        if is_train:
            self.labels = self.data['label'].values
            self.images = self.data.drop('label', axis=1).values
        else:
            self.images = self.data.values
            self.labels = None
        
        self.images = self.images.astype(np.float32) / 255.0
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = torch.tensor(self.images[idx]).view(1, 28, 28)
        if self.is_train:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return image, label
        return image


def train_and_save_model():
    print("加载数据...")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'digit_data', 'train.csv')
    full_dataset = DigitDataset(data_path, is_train=True)
    
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    model = CNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_val_acc = 0
    best_model_state = None
    epochs = 15
    
    print("开始训练...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_acc = 100 * correct / total
        
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        
        print(f'Epoch [{epoch+1}/{epochs}], Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
    
    model_path = os.path.join(os.path.dirname(__file__), 'model.pth')
    torch.save(best_model_state, model_path)
    print(f"\n模型已保存到: {model_path}")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    
    return model


if __name__ == '__main__':
    train_and_save_model()
