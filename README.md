# ☕ Coffee Leaf Disease Detection Web Application


---

## 📌 Project Overview

This project is a Deep Learning based web application that detects coffee leaf diseases using image classification.

Users can upload a coffee leaf image and the system predicts whether the leaf is:

- 🌿 Healthy
- 🍂 Leaf Rust Infected
-    Phoma Infected

The model is built using Convolutional Neural Networks (CNN) and deployed using Flask.

---

## 🧠 Tech Stack

- Python
- Flask
- PyTorch
- Torchvision
- NumPy
- Pillow
- HTML/CSS

---

## 📂 Project Structure

```
Coffee_leaf_prediction/
│
├── app.py
├── preprocess.py
├── coffee_leaf_disease_model.pth
├── requirements.txt
├── templates/
├── static/
└── README.md
```

---

## ⚙️ Features

- Upload coffee leaf image
- Real-time disease prediction
- Clean web interface
- End-to-end ML pipeline (training → deployment)

---

## 🚀 How to Run Locally

### 1️⃣ Clone the Repository

```
git clone https://github.com/yourusername/Coffee-Leaf-Disease-Detection.git
cd Coffee-Leaf-Disease-Detection
```

### 2️⃣ Create Virtual Environment (Optional but Recommended)

```
python -m venv venv
venv\Scripts\activate      (Windows)
source venv/bin/activate   (Mac/Linux)
```

### 3️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 4️⃣ Run the Application

```
python app.py
```

Open browser and go to:

```
http://127.0.0.1:5000
```

---

## 📊 Model Details

- Model Type: Convolutional Neural Network (CNN)
- Framework: PyTorch
- Task: Binary Image Classification
- Classes: Healthy / Leaf Rust / Leaf Phoma

---


---

## 💡 Future Improvements

- Add more disease categories
- Improve UI/UX design
- Deploy using Docker
- Add prediction confidence score

---

## 👨‍💻 Author

Sachin