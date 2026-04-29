"""
手写数字识别 Web 应用
使用 Flask 实现
"""

import os
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from flask import Flask, request, render_template_string, jsonify
import base64
from io import BytesIO

from model import CNN

app = Flask(__name__)

_model = None

def get_model():
    global _model
    if _model is None:
        _model = CNN()
        model_path = os.path.join(os.path.dirname(__file__), 'model.pth')
        _model.load_state_dict(torch.load(model_path, map_location='cpu'))
        _model.eval()
    return _model


def predict_digit(image):
    model = get_model()
    
    if isinstance(image, np.ndarray):
        if len(image.shape) == 3:
            if image.shape[2] == 4:
                image = image[:, :, :3]
            if image.shape[2] == 3:
                image = np.mean(image, axis=2)
        pil_img = Image.fromarray(image.astype(np.uint8))
    else:
        pil_img = image
    
    pil_img = pil_img.convert('L')
    pil_img = pil_img.resize((28, 28))
    
    img_arr = np.array(pil_img, dtype=np.float32) / 255.0
    
    if img_arr.mean() > 0.5:
        img_arr = 1.0 - img_arr
    
    tensor = torch.from_numpy(img_arr).unsqueeze(0).unsqueeze(0)
    
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        conf = probs[0][pred].item() * 100
    
    return pred, conf, probs[0]


HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>手写数字识别系统</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
        h1 { color: #333; text-align: center; }
        .container { display: flex; gap: 30px; justify-content: center; flex-wrap: wrap; }
        .upload-area { border: 2px dashed #ccc; padding: 30px; text-align: center; border-radius: 10px; }
        .upload-area:hover { border-color: #666; }
        input[type="file"] { margin: 20px 0; }
        button { background: #4CAF50; color: white; padding: 12px 30px; border: none; 
                 border-radius: 5px; cursor: pointer; font-size: 16px; }
        button:hover { background: #45a049; }
        .result { background: #f5f5f5; padding: 20px; border-radius: 10px; min-width: 300px; }
        .prediction { font-size: 48px; text-align: center; color: #4CAF50; font-weight: bold; }
        .confidence { text-align: center; color: #666; margin: 10px 0; }
        .probs { margin-top: 20px; }
        .prob-bar { display: flex; align-items: center; margin: 5px 0; }
        .prob-label { width: 30px; }
        .prob-value { flex: 1; background: #e0e0e0; height: 20px; border-radius: 3px; overflow: hidden; }
        .prob-fill { background: #4CAF50; height: 100%; transition: width 0.3s; }
        .prob-percent { width: 50px; text-align: right; margin-left: 10px; }
        img { max-width: 200px; max-height: 200px; margin: 10px; }
    </style>
</head>
<body>
    <h1>🔢 手写数字识别系统</h1>
    <div class="container">
        <div class="upload-area">
            <h3>上传手写数字图片</h3>
            <form id="uploadForm" enctype="multipart/form-data">
                <input type="file" name="file" id="fileInput" accept="image/*">
                <br>
                <button type="submit">识别</button>
            </form>
            <div id="preview"></div>
        </div>
        <div class="result" id="result" style="display: none;">
            <h3>预测结果</h3>
            <div class="prediction" id="prediction"></div>
            <div class="confidence" id="confidence"></div>
            <div class="probs" id="probs"></div>
        </div>
    </div>
    
    <script>
        document.getElementById('uploadForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            const formData = new FormData(this);
            const file = document.getElementById('fileInput').files[0];
            
            if (!file) {
                alert('请选择图片');
                return;
            }
            
            // 显示预览
            const reader = new FileReader();
            reader.onload = function(e) {
                document.getElementById('preview').innerHTML = 
                    '<img src="' + e.target.result + '" style="border-radius: 5px;">';
            };
            reader.readAsDataURL(file);
            
            // 发送请求
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                
                if (data.error) {
                    alert('错误: ' + data.error);
                    return;
                }
                
                document.getElementById('result').style.display = 'block';
                document.getElementById('prediction').textContent = data.prediction;
                document.getElementById('confidence').textContent = '置信度: ' + data.confidence.toFixed(2) + '%';
                
                let probsHtml = '';
                for (let i = 0; i < 10; i++) {
                    const prob = (data.probs[i] * 100).toFixed(1);
                    probsHtml += '<div class="prob-bar">' +
                        '<span class="prob-label">' + i + '</span>' +
                        '<div class="prob-value"><div class="prob-fill" style="width: ' + prob + '%"></div></div>' +
                        '<span class="prob-percent">' + prob + '%</span></div>';
                }
                document.getElementById('probs').innerHTML = probsHtml;
            } catch (err) {
                alert('请求失败: ' + err);
            }
        });
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': '没有上传文件'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'})
        
        image = Image.open(file.stream)
        
        pred, conf, probs = predict_digit(np.array(image))
        
        return jsonify({
            'prediction': pred,
            'confidence': conf,
            'probs': probs.tolist()
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=False)
