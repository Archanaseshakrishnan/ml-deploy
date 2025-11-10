from flask import Flask, request, jsonify, render_template
from PIL import Image
import io, time, base64, os
from redis import Redis
import torch
from model import load_model, predict_topk

app = Flask(__name__)

# Redis setup
REDIS_URL = os.getenv('REDIS_URL', 'redis://redis:6379/0')
CACHE_TTL = int(os.getenv('CACHE_TTL', '300'))

redis = Redis.from_url(REDIS_URL, decode_responses=True)

model, preprocess = load_model()

@app.route('/')
def home():
	return '<h2>PyTorch + Flask Inference API</h2><p>Use /predict endpoint to POST an image.</p>'

@app.route('/health')
def health():
	return jsonify({'status': 'ok'})

@app.route('/predict', methods=['POST'])
def predict():
	if 'file' not in request.files:
		return jsonify({'error': 'No file uploaded'}), 400

	file = request.files['file']
	content = file.read()
	key = f"img:{len(content)}:{base64.b64encode(content[:64]).decode()}"

	cached = redis.get(key)

	if cached:
		result = eval(cached)
		result['cached'] = True
		return jsonify(result)

	start = time.perf_counter()
	img = Image.open(io.BytesIO(content)).convert('RGB')
	topk = predict_topk(model, preprocess, img, k=5)
	latency = (time.perf_counter() - start) * 1000
	
	result = {'topk': topk, 'latency_ms': latency, 'cached': False}
	redis.setex(key, CACHE_TTL, str(result))
	return jsonify(result)

if __name__ == '__main__':
	app.run(host='0.0.0.0', port=8080)