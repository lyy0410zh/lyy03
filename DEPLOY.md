# 手写数字识别系统 - 部署指南

## 项目文件

```
web_app/
├── app.py              # Flask Web应用
├── model.py            # CNN模型定义
├── model.pth           # 训练好的模型权重
├── requirements.txt    # 依赖列表
├── render.yaml         # Render部署配置
├── .gitignore          # Git忽略文件
└── README.md           # 项目说明
```

## 步骤1: 推送代码到GitHub

在终端中执行以下命令：

```bash
cd web_app

# 如果还没登录GitHub，先配置
git config --global user.name "你的用户名"
git config --global user.email "你的邮箱"

# 添加所有文件
git add .

# 提交
git commit -m "Add digit recognition web app"

# 推送到GitHub
git push -u origin master
```

如果推送失败，可能需要：
1. 检查网络连接
2. 使用GitHub Desktop客户端推送
3. 或者使用SSH方式推送

## 步骤2: 在Render部署

### 方法A: 使用render.yaml (推荐)

1. 访问 https://render.com 并登录
2. 点击 "New" → "Blueprint"
3. 连接你的GitHub仓库 `lyy0410zh/lyy03`
4. Render会自动检测 `render.yaml` 配置
5. 点击 "Apply" 开始部署

### 方法B: 手动创建Web Service

1. 访问 https://render.com 并登录
2. 点击 "New" → "Web Service"
3. 连接GitHub仓库 `lyy0410zh/lyy03`
4. 设置以下参数：
   - **Name**: digit-recognizer (或任意名称)
   - **Region**: Singapore (离中国最近)
   - **Branch**: master
   - **Root Directory**: web_app
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python app.py`
   - **Instance Type**: Free

5. 点击 "Create Web Service"

## 步骤3: 获取公网链接

部署完成后，Render会提供一个链接，格式如：
```
https://digit-recognizer-xxxx.onrender.com
```

## 注意事项

1. **免费套餐限制**:
   - 15分钟无访问会休眠
   - 每月750小时免费
   - 首次访问可能需要等待30秒启动

2. **如果部署失败**:
   - 检查requirements.txt中的版本
   - 确保model.pth文件已推送
   - 查看Render的部署日志

3. **更新代码后**:
   ```bash
   git add .
   git commit -m "Update"
   git push
   ```
   Render会自动重新部署

## 本地测试

```bash
cd web_app
python app.py
```
访问 http://localhost:7860
