"""
手写数字识别 Web 应用 - 带手写画板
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
        * { box-sizing: border-box; }
        body { font-family: Arial, sans-serif; max-width: 1000px; margin: 20px auto; padding: 20px; background: #f5f5f5; }
        h1 { color: #333; text-align: center; margin-bottom: 30px; }
        .tabs { display: flex; justify-content: center; margin-bottom: 20px; }
        .tab { padding: 12px 30px; cursor: pointer; background: #ddd; border: none; font-size: 16px; transition: all 0.3s; }
        .tab:first-child { border-radius: 5px 0 0 5px; }
        .tab:last-child { border-radius: 0 5px 5px 0; }
        .tab.active { background: #4CAF50; color: white; }
        .tab:hover { background: #45a049; color: white; }
        .container { display: none; gap: 30px; justify-content: center; flex-wrap: wrap; }
        .container.active { display: flex; }
        .panel { background: white; padding: 25px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .upload-area { text-align: center; }
        .upload-area h3 { margin-top: 0; color: #333; }
        input[type="file"] { margin: 15px 0; }
        button { background: #4CAF50; color: white; padding: 12px 30px; border: none; 
                 border-radius: 5px; cursor: pointer; font-size: 16px; margin: 5px; }
        button:hover { background: #45a049; }
        button.clear { background: #f44336; }
        button.clear:hover { background: #d32f2f; }
        .result { min-width: 350px; }
        .prediction { font-size: 72px; text-align: center; color: #4CAF50; font-weight: bold; margin: 10px 0; }
        .confidence { text-align: center; color: #666; font-size: 18px; margin: 10px 0; }
        .top3 { margin: 20px 0; padding: 15px; background: #f9f9f9; border-radius: 8px; }
        .top3 h4 { margin: 0 0 10px 0; color: #333; }
        .top3-item { display: flex; align-items: center; margin: 8px 0; }
        .top3-rank { width: 25px; font-weight: bold; color: #4CAF50; }
        .top3-digit { width: 30px; font-size: 24px; font-weight: bold; }
        .top3-bar { flex: 1; background: #e0e0e0; height: 25px; border-radius: 3px; overflow: hidden; margin: 0 10px; }
        .top3-fill { background: linear-gradient(90deg, #4CAF50, #8BC34A); height: 100%; transition: width 0.3s; }
        .top3-percent { width: 60px; text-align: right; font-weight: bold; }
        .probs { margin-top: 15px; }
        .probs h4 { margin: 0 0 10px 0; color: #333; }
        .prob-bar { display: flex; align-items: center; margin: 4px 0; }
        .prob-label { width: 25px; font-weight: bold; }
        .prob-value { flex: 1; background: #e0e0e0; height: 18px; border-radius: 3px; overflow: hidden; }
        .prob-fill { background: #4CAF50; height: 100%; transition: width 0.3s; }
        .prob-percent { width: 55px; text-align: right; margin-left: 8px; font-size: 13px; }
        img { max-width: 200px; max-height: 200px; margin: 10px; border-radius: 5px; }
        
        /* Canvas styles */
        .canvas-container { text-align: center; }
        #drawCanvas { border: 3px solid #333; border-radius: 10px; cursor: crosshair; background: black; }
        .canvas-buttons { margin-top: 15px; }
        .hint { color: #666; font-size: 14px; margin-top: 10px; }
    </style>
</head>
<body>
    <h1>🔢 手写数字识别系统</h1>
    
    <div class="tabs">
        <button class="tab active" onclick="switchTab('draw')">✏️ 手写输入</button>
        <button class="tab" onclick="switchTab('upload')">📁 上传图片</button>
    </div>
    
    <!-- 手写输入 -->
    <div id="draw-container" class="container active">
        <div class="panel canvas-container">
            <h3>在下方画板中书写数字</h3>
            <canvas id="drawCanvas" width="280" height="280"></canvas>
            <div class="canvas-buttons">
                <button onclick="recognizeCanvas()">🔍 识别</button>
                <button class="clear" onclick="clearCanvas()">🗑️ 清空</button>
            </div>
            <p class="hint">提示：用鼠标或触摸屏在黑色区域书写数字 (0-9)</p>
        </div>
        <div class="panel result" id="draw-result" style="display: none;">
            <h3>识别结果</h3>
            <div class="prediction" id="draw-prediction"></div>
            <div class="confidence" id="draw-confidence"></div>
            <div class="top3" id="draw-top3"></div>
            <div class="probs" id="draw-probs"></div>
        </div>
    </div>
    
    <!-- 上传图片 -->
    <div id="upload-container" class="container">
        <div class="panel upload-area">
            <h3>上传手写数字图片</h3>
            <form id="uploadForm" enctype="multipart/form-data">
                <input type="file" name="file" id="fileInput" accept="image/*">
                <br>
                <button type="submit">🔍 识别</button>
            </form>
            <div id="preview"></div>
        </div>
        <div class="panel result" id="upload-result" style="display: none;">
            <h3>识别结果</h3>
            <div class="prediction" id="upload-prediction"></div>
            <div class="confidence" id="upload-confidence"></div>
            <div class="top3" id="upload-top3"></div>
            <div class="probs" id="upload-probs"></div>
        </div>
    </div>
    
    <script>
        // Tab switching
        function switchTab(tab) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.container').forEach(c => c.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById(tab + '-container').classList.add('active');
        }
        
        // Canvas drawing
        const canvas = document.getElementById('drawCanvas');
        const ctx = canvas.getContext('2d');
        let isDrawing = false;
        let lastX = 0;
        let lastY = 0;
        
        ctx.strokeStyle = 'white';
        ctx.lineWidth = 15;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        
        function startDrawing(e) {
            isDrawing = true;
            [lastX, lastY] = getPos(e);
        }
        
        function draw(e) {
            if (!isDrawing) return;
            e.preventDefault();
            const [x, y] = getPos(e);
            ctx.beginPath();
            ctx.moveTo(lastX, lastY);
            ctx.lineTo(x, y);
            ctx.stroke();
            [lastX, lastY] = [x, y];
        }
        
        function stopDrawing() {
            isDrawing = false;
        }
        
        function getPos(e) {
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;
            if (e.touches) {
                return [
                    (e.touches[0].clientX - rect.left) * scaleX,
                    (e.touches[0].clientY - rect.top) * scaleY
                ];
            }
            return [
                (e.clientX - rect.left) * scaleX,
                (e.clientY - rect.top) * scaleY
            ];
        }
        
        canvas.addEventListener('mousedown', startDrawing);
        canvas.addEventListener('mousemove', draw);
        canvas.addEventListener('mouseup', stopDrawing);
        canvas.addEventListener('mouseout', stopDrawing);
        canvas.addEventListener('touchstart', startDrawing);
        canvas.addEventListener('touchmove', draw);
        canvas.addEventListener('touchend', stopDrawing);
        
        function clearCanvas() {
            ctx.fillStyle = 'black';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            document.getElementById('draw-result').style.display = 'none';
        }
        clearCanvas();
        
        function recognizeCanvas() {
            const dataURL = canvas.toDataURL('image/png');
            
            fetch('/predict_canvas', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: dataURL })
            })
            .then(res => res.json())
            .then(data => {
                if (data.error) {
                    alert('错误: ' + data.error);
                    return;
                }
                showResult('draw', data);
            })
            .catch(err => alert('请求失败: ' + err));
        }
        
        // File upload
        document.getElementById('uploadForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            const formData = new FormData(this);
            const file = document.getElementById('fileInput').files[0];
            
            if (!file) {
                alert('请选择图片');
                return;
            }
            
            const reader = new FileReader();
            reader.onload = function(e) {
                document.getElementById('preview').innerHTML = 
                    '<img src="' + e.target.result + '" style="border-radius: 5px;">';
            };
            reader.readAsDataURL(file);
            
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
                showResult('upload', data);
            } catch (err) {
                alert('请求失败: ' + err);
            }
        });
        
        function showResult(prefix, data) {
            document.getElementById(prefix + '-result').style.display = 'block';
            document.getElementById(prefix + '-prediction').textContent = data.prediction;
            document.getElementById(prefix + '-confidence').textContent = '置信度: ' + data.confidence.toFixed(2) + '%';
            
            // Top 3
            const probs = data.probs;
            const sorted = probs.map((p, i) => ({digit: i, prob: p})).sort((a, b) => b.prob - a.prob).slice(0, 3);
            let top3Html = '<h4>🏆 Top 3 预测</h4>';
            sorted.forEach((item, idx) => {
                const prob = (item.prob * 100).toFixed(1);
                top3Html += '<div class="top3-item">' +
                    '<span class="top3-rank">#' + (idx + 1) + '</span>' +
                    '<span class="top3-digit">' + item.digit + '</span>' +
                    '<div class="top3-bar"><div class="top3-fill" style="width: ' + prob + '%"></div></div>' +
                    '<span class="top3-percent">' + prob + '%</span></div>';
            });
            document.getElementById(prefix + '-top3').innerHTML = top3Html;
            
            // All probabilities
            let probsHtml = '<h4>📊 全部概率分布</h4>';
            for (let i = 0; i < 10; i++) {
                const prob = (probs[i] * 100).toFixed(1);
                probsHtml += '<div class="prob-bar">' +
                    '<span class="prob-label">' + i + '</span>' +
                    '<div class="prob-value"><div class="prob-fill" style="width: ' + prob + '%"></div></div>' +
                    '<span class="prob-percent">' + prob + '%</span></div>';
            }
            document.getElementById(prefix + '-probs').innerHTML = probsHtml;
        }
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


@app.route('/predict_canvas', methods=['POST'])
def predict_canvas():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': '没有图片数据'})
        
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        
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
