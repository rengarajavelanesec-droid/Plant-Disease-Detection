# 🌿 Plant Disease Detection Using Deep Learning
## 🚀 Live Demo

Try the application here:

[🌿 Plant Disease Detection – Live Demo](https://plant-disease-detection-afff24mxnv5wtafbgxkbiv.streamlit.app/)
## 📌 Project Overview

Plant Disease Detection is a deep learning-based application that identifies plant leaf diseases from uploaded images.

The project uses **MobileNetV2 Transfer Learning** to classify plant leaves into 38 disease categories. A Streamlit web application allows users to upload leaf images and view predictions with confidence scores.

## 🎯 Key Features

- Plant disease classification across 38 classes.
- Top 3 disease predictions.
- Prediction confidence scores.
- Grad-CAM heatmap visualization to explain model attention.
- Model performance dashboard.
- Confusion matrix visualization.
- Interactive Streamlit web application.

## 🧠 Model Architecture

- Model: MobileNetV2
- Approach: Transfer Learning
- Pretrained Weights: ImageNet
- Input Image Size: 224 × 224
- Output Classes: 38
- Optimizer: Adam
- Loss Function: Categorical Crossentropy
- Training Epochs: 5

## 📊 Model Performance

| Metric | Score |
|---|---:|
| Training Accuracy | 95.85% |
| Validation Accuracy | 94.86% |
| Macro Precision | 0.94 |
| Macro Recall | 0.92 |
| Macro F1-Score | 0.93 |
| Weighted F1-Score | 0.95 |

*Note: Results are based on the validation split of the PlantVillage dataset.*

## 🗂️ Dataset

- Dataset: PlantVillage
- Total Images: 54,305
- Training Images: 43,456
- Validation Images: 10,849
- Number of Classes: 38
- Number of Plant Species: 14

The dataset is divided into training and validation subsets using an 80:20 split.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Pillow

## 📁 Project Structure

```text
Plant_Disease_Detection/
│
├── dataset/
│   └── color/
│
├── app.py
├── preprocessing.py
├── train_model.py
├── evaluate_model.py
├── test_setup.py
├── class_indices.json
├── best_plant_model.keras
├── plant_disease_model.keras
├── confusion_matrix.png
└── README.md
```

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to project folder

```bash
cd Plant_Disease_Detection
```

### 3. Create virtual environment

```bash
python -m venv venv
```

### 4. Activate virtual environment (Windows)

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn opencv-python streamlit pillow
```

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 🔬 Model Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to generate heatmaps that visualize image regions influencing the model's prediction.

## ⚠️ Limitations

- The model is trained and validated using the PlantVillage dataset.
- Real-world field images may differ from the training images.
- Predictions are indicative and should not replace expert agricultural diagnosis.

## 🚀 Future Enhancements

- Improve performance on real-world field images.
- Add disease treatment recommendations.
- Develop a mobile-friendly application.
- Expand the dataset with additional plant diseases.

## 👨‍💻 Project Category

Artificial Intelligence | Deep Learning | Computer Vision | Transfer Learning
