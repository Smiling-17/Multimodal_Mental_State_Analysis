from ultralytics import YOLO
import torch
import yaml
import numpy as np

with open('./configs/config.yaml', encoding="utf-8") as f:
    config = yaml.safe_load(f)

model_path = config['yolo']['model_path']
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

model = YOLO(model_path, verbose=0).to(device)
model.eval()

def detection(img_bgr:np.array):
    result = model.predict(img_bgr, save=False, verbose=False)[0]
    bboxes = result.boxes.xyxy
    
    return bboxes.cpu().numpy()
