# DermAI: Skin Disease Detector from Mobile Images Using Deep Learning

## 1. Project Overview

DermAI is a deep learning-based skin disease classification project developed to identify and classify different types of skin lesions from uploaded images.

The project uses the HAM10000 dataset and Convolutional Neural Network (CNN) architectures, including EfficientNetB0 and MobileNetV2, for image classification.

A Flask-based web application provides an interface for users to upload skin images and view AI-generated prediction results.

**Project Title:** DermAI: Skin Disease Detector from Mobile Images Using Deep Learning

**Technology Domain:** Artificial Intelligence, Machine Learning, Deep Learning, Web Development

## 2. Objectives

- Develop a deep learning model for skin lesion classification.
- Explore different CNN architectures.
- Perform image preprocessing and data augmentation.
- Train and evaluate models using the HAM10000 dataset.
- Convert the trained model into ONNX format.
- Develop a Flask-based web application for model inference.
- Provide a simple interface for viewing prediction results.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | EfficientNetB0, MobileNetV2 |
| Dataset | HAM10000 |
| Image Processing | Pillow, NumPy |
| Model Format | Keras, ONNX |
| Model Inference | ONNX Runtime |
| Backend | Flask, Flask-CORS |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Development Environment | Google Colab, Anaconda |
| Version Control | Git, GitHub |

## 4. Dataset Description

The project uses the HAM10000 (Human Against Machine with 10000 training images) dataset.

The dataset contains dermoscopic images belonging to seven different categories of skin lesions.

### Dataset Classes

| Class | Description |
|---|---|
| AKIEC | Actinic keratoses and intraepithelial carcinoma |
| BCC | Basal cell carcinoma |
| BKL | Benign keratosis-like lesions |
| DF | Dermatofibroma |
| MEL | Melanoma |
| NV | Melanocytic nevi |
| VASC | Vascular lesions |

The original dataset contains 10,015 images. After excluding one unusable image, 10,014 images were used.

### Dataset Distribution

| Class | Number of Images |
|---|---:|
| NV | 6,705 |
| MEL | 1,113 |
| BKL | 1,099 |
| BCC | 513 |
| AKIEC | 327 |
| VASC | 142 |
| DF | 115 |
| **Total** | **10,014** |

### Dataset Split

The dataset was divided into training, validation, and testing sets using lesion-based splitting to avoid images of the same lesion appearing in different sets.

| Dataset | Images |
|---|---:|
| Training | 6,999 |
| Validation | 1,528 |
| Testing | 1,487 |
| **Total** | **10,014** |

## 5. Project Methodology

The project follows these major steps:

1. Dataset Collection – Obtain the HAM10000 dataset.
2. Data Preprocessing – Resize images to 224 × 224 pixels and convert them into RGB format.
3. Data Splitting – Divide the dataset into training, validation, and testing sets using lesion-based splitting.
4. Model Development – Train different deep learning architectures.
5. Model Fine-Tuning – Fine-tune EfficientNetB0 to improve classification performance.
6. Model Evaluation – Evaluate the trained models using accuracy, balanced accuracy, macro F1-score, and class-wise recall.
7. Model Conversion – Convert the trained EfficientNetB0 model into ONNX format.
8. Web Application Development – Integrate the model with a Flask application.

## 6. Models Implemented

The following models were explored:

- MobileNetV2
- EfficientNetB0 (Frozen)
- EfficientNetB0 (Fine-Tuned)

### Model Performance Comparison

| Metric | MobileNetV2 | EfficientNetB0 Frozen | EfficientNetB0 Fine-Tuned |
|---|---:|---:|---:|
| Accuracy | 67.92% | 62.81% | 66.38% |
| Balanced Accuracy | 39.28% | 44.36% | 56.04% |
| Macro F1-Score | 29.43% | 32.05% | 42.43% |
| Melanoma Recall | 15% | 25% | 41% |
| BKL Recall | 1% | 8% | 26% |
| DF Recall | 0% | 20% | 40% |

The fine-tuned EfficientNetB0 model achieved a balanced accuracy of 56.04% and a macro F1-score of 42.43%.

## 7. Model Conversion and Integration

The fine-tuned EfficientNetB0 model was saved in Keras format and converted into ONNX format.

Model artifacts:

- `DermAI_EfficientNetB0_FineTuned.keras`
- `DermAI_EfficientNetB0_FineTuned.onnx`
- `DermAI_model_config.json`

The ONNX model was tested against the Keras model to verify prediction consistency.

The maximum numerical difference observed between their outputs was approximately 4.77 × 10⁻⁷.

The Flask application uses ONNX Runtime for model inference.

## 8. Web Application Features

The Flask-based application provides the following features:

### Patient Module
- Patient registration and login.
- Upload skin lesion images.
- Receive AI-generated classification results.
- View previous reports.
- View doctor-provided prescriptions.

### Doctor Module
- Doctor registration and login.
- View patient reports.
- Access uploaded report images.
- Review AI prediction results.
- Save prescriptions for patients.

### Application Technologies
- Flask for backend development.
- HTML, CSS, and JavaScript for the user interface.
- SQLite for database management.
- ONNX Runtime for model prediction.

## 9. Project Folder Structure

```text
DermAI/
│
├── backend/
│   └── dermai_app/
│       ├── app.py
│       ├── index.html
│       └── README.md
│
├── frontend/
├── ml/
├── ml_pipeline/
├── models/
├── reports/
├── scripts/
├── sample_data/
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

The existing group repository contains additional backend, frontend, and machine learning components.

## 10. Installation and Execution

### Prerequisites

- Python 3.10
- Anaconda or Miniconda
- Git
- Required model files

### Step 1: Clone the Repository

```bash
git clone https://github.com/springboardmentor969-cpu/DermAI-Skin-Disease-Detector-from-Mobile-Images-Using-Deep-Learning-Group-1.git
```

### Step 2: Navigate to the Application Directory

```bash
cd DermAI-Skin-Disease-Detector-from-Mobile-Images-Using-Deep-Learning-Group-1/backend/dermai_app
```

### Step 3: Create a Conda Environment

```bash
conda create -n dermai python=3.10
conda activate dermai
```

### Step 4: Install Dependencies

```bash
pip install Flask Flask-Cors Pillow numpy onnxruntime
```

### Step 5: Add the Model Files

Place the required ONNX model and configuration JSON file in the model directory configured in `app.py`.

Required files:

- `DermAI_EfficientNetB0_FineTuned.onnx`
- `DermAI_model_config.json`

The model weights and dataset must be obtained separately if they are not included in the repository.

### Step 6: Run the Application

```bash
python app.py
```

### Step 7: Open the Application

Open the following URL in your browser:

```text
http://127.0.0.1:5000/
```

## 11. GitHub Contribution and Push Process

The project code was uploaded to the mentor's GitHub repository using a separate personal branch.

### Repository

https://github.com/springboardmentor969-cpu/DermAI-Skin-Disease-Detector-from-Mobile-Images-Using-Deep-Learning-Group-1

### Personal Branch

`K-Poojitha`

### Git Commands Used

**Step 1: Clone the Repository**

```bash
git clone --branch K-Poojitha https://github.com/springboardmentor969-cpu/DermAI-Skin-Disease-Detector-from-Mobile-Images-Using-Deep-Learning-Group-1.git
```

**Step 2: Navigate to the Repository**

```bash
cd DermAI-Skin-Disease-Detector-from-Mobile-Images-Using-Deep-Learning-Group-1
```

**Step 3: Check the Current Branch**

```bash
git branch
```

**Step 4: Add Project Files**

```bash
git add backend/dermai_app/app.py backend/dermai_app/index.html
```

**Step 5: Check Changes**

```bash
git status
```

**Step 6: Commit the Changes**

```bash
git commit -m "Add Poojitha's DermAI Flask application"
```

**Step 7: Push Code to GitHub**

```bash
git push origin K-Poojitha
```

### Uploaded Files

```text
backend/dermai_app/
│
├── app.py
└── index.html
```

The initial application commit was successfully pushed to the `K-Poojitha` branch.

## 12. Limitations

- The model was trained using dermoscopic images from HAM10000.
- Performance on ordinary mobile phone photographs has not been validated.
- The dataset contains an imbalance between disease categories.
- Classification performance varies across different skin lesion categories.
- The model is experimental and is not suitable for clinical diagnosis.
- Model predictions and confidence scores should not be treated as medical conclusions.

## 13. Future Enhancements

- Implement DenseNet121 architecture.
- Explore Vision Transformer (ViT).
- Implement Grad-CAM for model explainability.
- Improve confidence calibration.
- Develop improved risk interpretation.
- Enhance the patient and doctor dashboard.
- Improve model performance using additional datasets.
- Perform validation using appropriate real-world mobile images.

## 14. Conclusion

DermAI demonstrates the application of deep learning techniques for skin lesion image classification.

The project explores multiple CNN architectures, performs model fine-tuning and evaluation, and integrates the trained model into a Flask-based web application.

It provides practical experience in artificial intelligence, deep learning, image processing, model deployment, database integration, and web application development.

**Note:** DermAI is an educational and experimental project. It must not be used as a replacement for professional medical advice or diagnosis.

## 15. Author

**Project Contributor:** Poojitha Kommu

**Project:** DermAI – Skin Disease Detector from Mobile Images Using Deep Learning

**GitHub Branch:** `K-Poojitha`
