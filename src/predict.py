from transform import transform_img
import os
import logging
from utils import load_config, load_model_weights_for_inference
from model_builder import EfficientNetV2S
import torch
from PIL import Image



config = load_config()
NUM_CLASSES = config['training']['num_classes']
checkpoint_path = config['checkpoint']['path']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = EfficientNetV2S(NUM_CLASSES)
model = load_model_weights_for_inference(model, os.path.join(checkpoint_path, 'last.pt'), device)

def predict(model, image_path):
    transform = transform_img('test')
    image = transform(Image.open(image_path).convert("RGB"))
    image = torch.unsqueeze(image, dim=0).to(device)

    with torch.no_grad():
        output = model(image)
        print(output.shape)
        probs = torch.softmax(output, dim=1)
        _, predicted = torch.max(probs, 1)
        print(predicted)
    return predicted.item(), probs.cpu().numpy()

if __name__ == '__main__':
    label, probs = predict(model, '../test/cow.jpg')
    print(f"Predicted class: {label}")
    print(f"Probabilities: {probs}")
