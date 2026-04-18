from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import os
import time

app = Flask(__name__)
CORS(app)  # 解决跨域问题

# 配置上传/输出文件夹
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 图片缩放（大图片会导致拼接失败，统一缩放到最大宽度1000）
def resize_image(img, max_width=1000):
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(img, (new_w, new_h))
    return img

# 拼接接口
@app.route('/stitch', methods=['POST'])
def stitch():
    try:
        # 获取上传的图片
        files = request.files.getlist("images")
        if len(files) < 2:
            return jsonify({"error": "至少上传2张图片"}), 400

        # 读取并处理图片
        imgs = []
        for file in files:
            # 读取图片字节
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img is None:
                return jsonify({"error": "文件不是有效图片"}), 400
            # 缩放优化
            img = resize_image(img)
            imgs.append(img)

        # 创建拼接器
        stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
        status, pano = stitcher.stitch(imgs)

        # 判断拼接结果
        if status != cv2.Stitcher_OK:
            return jsonify({"error": f"拼接失败，错误码：{status}，请更换重叠度更高的图片"}), 400

        # 保存拼接结果
        output_path = os.path.join(UPLOAD_FOLDER, f"pano_{int(time.time())}.jpg")
        cv2.imwrite(output_path, pano)

        # 返回拼接好的图片
        return send_file(output_path, mimetype='image/jpeg')

    except Exception as e:
        return jsonify({"error": f"服务异常：{str(e)}"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
