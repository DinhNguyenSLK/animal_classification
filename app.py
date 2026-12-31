from flask import Flask, render_template, request, jsonify
import os
from src.utils import load_config, load_model_weights_for_inference
from src.model_builder import EfficientNetV2S
from src.transform import transform_img
import torch
from PIL import Image
import io

app = Flask(__name__)


ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
config = load_config('./configs/config.yaml')
NUM_CLASSES = config['training']['num_classes']
checkpoint_path = config['checkpoint']['path']
current_file_path = os.path.abspath(__file__)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Loading model for inference...')
try:
    model = EfficientNetV2S(NUM_CLASSES)
    model = load_model_weights_for_inference(model, './output/model/best.pt', device)
    print('Model loaded successfully.')
except Exception as e:
    print(f"Error loading model: {e}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_image(image_bytes):

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))

    transform = transform_img('test')
    img = transform(img)
    img = torch.unsqueeze(img, dim=0).to(device)
    return img

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'})
        if file and allowed_file(file.filename):
            try:
                image_bytes = file.read()
                img = process_image(image_bytes)
                with torch.no_grad():
                    prediction = model(img)
                    prob = torch.softmax(prediction, dim=1)
                probs_list = prob.cpu().numpy().tolist()[0]
                print(probs_list)
                return jsonify({'probs': probs_list,
                            'success': True})
            
            except Exception as e:
                return jsonify({'error': f'Error processing image: {str(e)}', 'success': False})
        else:
            return jsonify({'error': 'Invalid file type', 'success': False})
       
    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=False)
