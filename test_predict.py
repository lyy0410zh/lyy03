"""
测试图片预测功能
"""

import os
import torch
import numpy as np
from PIL import Image
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import CNN

def test_image(image_path):
    print(f"测试图片: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"错误: 图片文件不存在")
        return
    
    model = CNN()
    model_path = os.path.join(os.path.dirname(__file__), 'model.pth')
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    print("模型加载成功")
    
    image = Image.open(image_path)
    print(f"原始图片大小: {image.size}, 模式: {image.mode}")
    
    image = image.convert('L')
    print(f"转换后模式: {image.mode}")
    
    try:
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
    except:
        image = image.resize((28, 28), Image.LANCZOS)
    
    img_array = np.array(image)
    print(f"数组形状: {img_array.shape}, 值范围: [{img_array.min()}, {img_array.max()}]")
    
    if np.mean(img_array) > 127:
        print("检测到白底黑字，进行反色处理")
        img_array = 255 - img_array
    
    img_array = img_array.astype(np.float32) / 255.0
    print(f"归一化后值范围: [{img_array.min()}, {img_array.max()}]")
    
    img_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0)
    print(f"张量形状: {img_tensor.shape}")
    
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        predicted = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted].item() * 100
    
    print(f"\n预测结果: {predicted}")
    print(f"置信度: {confidence:.2f}%")
    
    print("\n所有类别概率:")
    for i in range(10):
        print(f"  数字 {i}: {probabilities[0][i].item()*100:.2f}%")

if __name__ == '__main__':
    test_image(r"d:\HuaweiMoveData\Users\刘悦悦2024\Desktop\机器学习\3\image.png")
