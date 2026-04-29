# 手写数字识别系统

基于CNN的手写数字识别Web应用，支持上传图片进行在线预测。

## 项目结构

```
web_app/
├── app.py              # Gradio Web应用
├── model.py            # CNN模型定义
├── train_model.py      # 模型训练脚本
├── model.pth           # 训练好的模型权重
├── requirements.txt    # 依赖列表
└── README.md           # 项目说明
```

## 模型结构

```
输入(1×28×28) → Conv1(32) + ReLU + MaxPool → Conv2(64) + ReLU + MaxPool → Flatten → FC(128) → FC(10)
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型（如果还没有模型文件）

```bash
python train_model.py
```

### 3. 启动Web应用

```bash
python app.py
```

访问 http://localhost:7860 使用应用。

## 功能特点

- 📤 上传图片识别
- 📊 显示置信度分布
- 🎯 Top-10 预测结果展示
- 🖼️ 自动图片预处理（灰度化、缩放、反色）

## 部署到 Render

1. 将整个 `web_app` 目录推送到 GitHub 仓库
2. 在 Render 创建新的 Web Service
3. 设置：
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `python app.py`
4. 部署完成后获取公网访问链接

## 技术栈

- **深度学习框架:** PyTorch
- **Web框架:** Gradio
- **图像处理:** Pillow, NumPy

## 作者

GitHub: [lyy0410zh/lyy03](https://github.com/lyy0410zh/lyy03)
