import os
import torch
import numpy as np

from torchvision import transforms
from transformers import AutoModelForImageSegmentation
from PIL import Image

input_folder = os.path.join('data', 'val', 'american_chameleon')
output_folder = os.path.join('results','rbmg2')


os.makedirs(output_folder, exist_ok=True)

# https://huggingface.co/briaai/RMBG-2.0 following the usage guide
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = AutoModelForImageSegmentation.from_pretrained('briaai/RMBG-2.0', trust_remote_code=True).eval().to(device)

# Data settings
image_size = (1024, 1024)
transform_image = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg'))][:5]
print(f"Images Found: {len(image_files)}")
for filename in image_files:
    img_path = os.path.join(input_folder, filename)
    image = Image.open(img_path).convert("RGB")

    input_images = transform_image(image).unsqueeze(0).to(device)

    
    # Prediction
    with torch.no_grad():
        preds = model(input_images)[-1].sigmoid().cpu()
        
    pred = preds[0].squeeze()
    pred_pil = transforms.ToPILImage()(pred)
    mask = pred_pil.resize(image.size)

    clean_name = os.path.splitext(filename)[0]

    mask = mask.convert("L")
    mask.save(os.path.join(output_folder, f"mask_{clean_name}.png"))

    # jpg -> png transformation for alpha mask
    image.putalpha(mask)
    image.save(os.path.join(output_folder, f"result_{clean_name}.png")) 
