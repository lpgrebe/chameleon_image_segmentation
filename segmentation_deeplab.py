import os
import torch
import numpy as np

from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from PIL import Image

input_folder = os.path.join('data', 'val', 'american_chameleon')
output_folder = os.path.join('results','deeplab')


os.makedirs(output_folder, exist_ok=True)

# https://docs.pytorch.org/vision/stable/models.html
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

weights = DeepLabV3_ResNet50_Weights.DEFAULT
model = deeplabv3_resnet50(weights=weights).to(device)
model.eval()

preprocess = weights.transforms()

image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg'))][:5]
print(f"Images Found: {len(image_files)}")
for filename in image_files:
    img_path = os.path.join(input_folder, filename)
    input_img = Image.open(img_path)#.convert("RGB") #if images were not in color or not in jpg(png has a 4th channel. we need exactly 3 -> convert RGB)

    input_tensor = preprocess(input_img).unsqueeze(0).to(device)

    with torch.no_grad(): # because we dont need the gradient if we just want to evaluate and get the results
        output = model(input_tensor)['out'][0]
    
    prediction = output.argmax(0)
    mask = (prediction > 0).to(torch.uint8) * 255

    mask_np = mask.cpu().numpy()

    mask_image = Image.fromarray(mask_np)
    mask_image.save(os.path.join(output_folder, f"mask_{filename}"))