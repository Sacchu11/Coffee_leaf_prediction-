import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import timm
import numpy as np

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define class labels
class_labels = ['Healthy', 'Leaf Rust', 'Phoma']  # Same order used in training

# Load model
model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=len(class_labels))
model.load_state_dict(torch.load('coffee_leaf_disease_model.pth', map_location=device))
model.to(device)
model.eval()

# Image transform (same as training)
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Test image paths
test_images = [
    'Coffee_leaf_prediction/test_images/1200_338.jpg',
    'Coffee_leaf_prediction/test_images/1200_339.jpg',
    'Coffee_leaf_prediction/test_images/1200_340.jpg',
    'Coffee_leaf_prediction/test_images/2300_149.jpg',
    'Coffee_leaf_prediction/test_images/1200_347.jpg',
    'Coffee_leaf_prediction/test_images/1200_348.jpg',
    'Coffee_leaf_prediction/test_images/1200_349.jpg'
]

# Predict for each image
for img_path in test_images:
    if os.path.exists(img_path):
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)  # Add batch dimension

        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            predicted_class = class_labels[pred_idx]
            confidence = probs[0][pred_idx].item()

        print(f"Image: {img_path} -> Predicted: {predicted_class} ({confidence:.2f})")
    else:
        print(f"Error: {img_path} not found.")
