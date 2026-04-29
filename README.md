# 手写数字识别系统

基于CNN的手写数字识别Web应用，支持手写画板输入和图片上传识别。

## 功能特点

- ✏️ **手写画板输入** - 在网页上直接手写数字
- 📁 **图片上传识别** - 上传手写数字图片进行识别
- 🏆 **Top-3 预测结果** - 显示最可能的3个数字及置信度
- 📊 **概率分布条形图** - 显示所有数字的概率分布
- 📱 **触摸屏支持** - 支持手机和平板触摸输入

## 项目结构

```
web_app/
├── app.py              # Flask Web应用
├── model.py            # CNN模型定义
├── train_model.py      # 模型训练脚本
├── model.pth           # 训练好的模型权重
├── requirements.txt    # 依赖列表
├── render.yaml         # Render部署配置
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

## 使用说明

### 手写输入模式

1. 点击"手写输入"标签页
2. 在黑色画板上用鼠标或触摸屏书写数字
3. 点击"识别"按钮查看结果
4. 点击"清空"按钮重新书写

### 上传图片模式

1. 点击"上传图片"标签页
2. 选择一张手写数字图片
3. 点击"识别"按钮查看结果

## 部署到 Render

1. 将代码推送到 GitHub
2. 在 Render 创建 Web Service
3. 设置：
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `python app.py`
4. 部署完成后获取公网链接

## 技术栈

- **深度学习框架:** PyTorch
- **Web框架:** Flask
- **前端:** HTML5 Canvas + JavaScript
- **图像处理:** Pillow, NumPy

## 作者

GitHub: [lyy0410zh/lyy03](https://github.com/lyy0410zh/lyy03)
