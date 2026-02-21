import os
import torch
import numpy as np
from PIL import Image
from flask import Flask, render_template, request
from torchvision import transforms
from werkzeug.utils import secure_filename
import timm  # EfficientNet from timm

# Flask setup
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploaded/'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the trained model
class_labels = ['Healthy', 'Rust', 'Phoma']
model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=len(class_labels))
model.load_state_dict(torch.load('coffee_leaf_disease_model.pth', map_location=device))
model.to(device)
model.eval()

# Image transforms (same as during training)
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    image_path = None

    if request.method == 'POST':
        file = request.files.get('image')
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            # Preprocess image
            try:
                img = Image.open(filepath).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(img_tensor)
                    probs = torch.nn.functional.softmax(output, dim=1)
                    pred_idx = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_idx].item()

                predicted_class = class_labels[pred_idx]
                prediction = f"Predicted: {predicted_class} ({confidence:.2f})"
                image_path = os.path.join('static', 'uploaded', filename)

            except Exception as e:
                return f"Prediction error: {str(e)}"
        else:
            return "Invalid file format or no file uploaded."

    return render_template('index.html', prediction=prediction, image_path=image_path)

if __name__ == '__main__':
    app.run(debug=True)
