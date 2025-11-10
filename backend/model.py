import torch
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

def load_model():
	weights = ResNet18_Weights.DEFAULT
	model = resnet18(weights=weights)
	model.eval()
	preprocess = weights.transforms()
	return model, preprocess

def predict_topk(model, preprocess, img: Image.Image, k: int = 5):
	t = preprocess(img).unsqueeze(0)
	with torch.no_grad():
		logits = model(t)
		probs = torch.nn.functional.softmax(logits, dim=1)
		top_probs, top_idxs = probs.topk(k)
	top_probs = top_probs.squeeze(0).tolist()
	top_idxs = top_idxs.squeeze(0).tolist()
	classes = ResNet18_Weights.DEFAULT.meta['categories']
	return [{'label': classes[i], 'prob': float(p)} for p, i in zip(top_probs, top_idxs)]