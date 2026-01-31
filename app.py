from flask import Flask, render_template, request, jsonify
from PIL import Image
import torch
import torch.nn as nn
import io
import base64
import numpy as np

app = Flask(__name__)


# 创建与训练时相同的模型结构
device = torch.device('cpu')
model = torch.load('lenet_mnist_complete.pth', weights_only=False)
model.to(device)
model.eval()


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    # 获取画布图像
    data = request.get_json()
    image_data = data['image'].split(',')[1]

    # 解码图像
    image = Image.open(io.BytesIO(base64.b64decode(image_data)))

    # 预处理（与训练时相同）
    image = image.convert('L').resize((28, 28))
    img_array = np.array(image)
    img_array = 255 - img_array  # 反色
    img_array = img_array / 255.0

    # 转换为tensor
    img_tensor = torch.FloatTensor(img_array).unsqueeze(0).unsqueeze(0)

    # 预测
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        predicted = torch.argmax(output, dim=1)
        confidence = probabilities[0][predicted].item()

    return jsonify({
        'digit': predicted.item(),
        'confidence': round(confidence * 100, 1)
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)