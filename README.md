# Smart Waste Classification Using CNN

A deep learning project that classifies waste images into five recyclable categories — **Cardboard, Glass, Metal, Paper, and Plastic** — using a Convolutional Neural Network (CNN) built with TensorFlow/Keras, deployed as an interactive web application with Streamlit.

> **Test Accuracy: 69.4% (369 images) | Macro F1-Score: 0.690**

---

## Table of Contents

- [Team Members](#team-members)
- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Pipeline](#training-pipeline)
- [Results](#results)
- [Screenshots](#screenshots)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Google Colab](#google-colab)
- [Technologies Used](#technologies-used)
- [License](#license)

---

## Team Members

| Name    | Roll Number |
|---------|-------------|
| Sami    | 227         |
| Huraira | 217         |
| Hassaan | 332         |

---

## Project Overview

Improper waste disposal is a growing environmental concern. This project addresses the problem by building an **AI-powered waste classification system** that can automatically identify the material type of a waste item from a photograph. The system helps users determine the correct recycling category, promoting better waste management practices.

### Objectives

- Build a CNN model capable of classifying waste images into 5 categories
- Achieve reliable accuracy with a confidence-based prediction system
- Deploy the model as a user-friendly web application
- Provide recycling tips based on the predicted waste type

---

## Features

- **Image Classification**: Upload a photo of a waste item and get an instant prediction
- **Confidence Score**: Displays prediction confidence with a threshold-based uncertainty warning (below 60%)
- **Recycling Tips**: Provides category-specific recycling guidance
- **Probability Breakdown**: Shows prediction probabilities for all five categories
- **Data Augmentation**: Training uses random flips, rotations, zoom, translation, and contrast adjustments to improve generalization
- **Near-Duplicate Detection**: Custom preprocessing pipeline that detects and groups near-duplicate images to prevent data leakage between splits

---

## Dataset

The project uses the **TrashNet** dataset (Gary Thung & Mindy Yang, MIT License).

| Category  | Train | Validation | Test | Total |
|-----------|------:|----------:|-----:|------:|
| Cardboard |   283 |        60 |   60 |   403 |
| Glass     |   341 |        80 |   80 |   501 |
| Metal     |   280 |        60 |   69 |   409 |
| Paper     |   414 |        90 |   90 |   594 |
| Plastic   |   331 |        79 |   70 |   480 |
| **Total** | **1649** | **369** | **369** | **2387** |

- **Split Ratio**: 70% Train / 15% Validation / 15% Test
- **Image Size**: Resized to 128 x 128 pixels (RGB)
- **Leakage Prevention**: Near-duplicate images are grouped and kept within the same split

---

## Model Architecture

A custom Sequential CNN with 4 convolutional blocks:

```
Input (128 x 128 x 3)
    │
    ├── Rescaling (0–255 → 0–1)
    │
    ├── Conv2D(32, 3x3) + ReLU → MaxPooling (128→64)     # Edges & colors
    ├── Conv2D(64, 3x3) + ReLU → MaxPooling (64→32)      # Textures
    ├── Conv2D(128, 3x3) + ReLU → MaxPooling (32→16)     # Object parts
    ├── Conv2D(128, 3x3) + ReLU → MaxPooling (16→8)      # Larger shapes
    ├── Dropout(0.25)
    │
    ├── Flatten (8192 values)
    ├── Dense(128) + ReLU
    ├── Dropout(0.5)
    └── Dense(5) + Softmax → Output (5 classes)
```

- **Optimizer**: Adam (learning rate: 1e-3)
- **Loss**: Sparse Categorical Crossentropy
- **Callbacks**: EarlyStopping (patience=10), ModelCheckpoint, ReduceLROnPlateau

### Data Augmentation (Training Only)

- Random horizontal & vertical flip
- Random rotation (±15%)
- Random zoom (±15%)
- Random translation (±10%)
- Random contrast (±15%)

---

## Training Pipeline

The project follows a structured 5-step pipeline:

| Step | Script            | Description                                           |
|------|-------------------|-------------------------------------------------------|
| 1    | `prepare_data.py` | Downloads TrashNet, removes duplicates, splits 70/15/15 |
| 2    | `cnn_model.py`    | Defines the CNN architecture and augmentation layers  |
| 3    | `train.py`        | Trains the model with early stopping and saves the best weights |
| 4    | `evaluate.py`     | Evaluates on the test set, generates metrics and plots |
| 5    | `app.py`          | Streamlit web app for real-time predictions           |

Shared preprocessing logic lives in `preprocessing.py` to ensure consistency between training and inference.

---

## Results

### Classification Report (Test Set)

| Category  | Precision | Recall | F1-Score | Support |
|-----------|----------:|-------:|---------:|--------:|
| Cardboard |     0.754 |  0.717 |    0.735 |      60 |
| Glass     |     0.647 |  0.550 |    0.595 |      80 |
| Metal     |     0.518 |  0.638 |    0.571 |      69 |
| Paper     |     0.811 |  0.856 |    0.832 |      90 |
| Plastic   |     0.750 |  0.686 |    0.716 |      70 |
| **Macro Avg** | **0.696** | **0.689** | **0.690** | **369** |

### Key Metrics

| Metric              | Value  |
|---------------------|--------|
| Test Accuracy       | 69.4%  |
| Test Loss           | 0.806  |
| Macro F1-Score      | 0.690  |
| Weighted F1-Score   | 0.694  |
| Confidence Threshold| 60%    |

### Confidence Threshold Analysis

When the model is confident (≥60%), accuracy improves significantly:

| Split      | % Answered | Accuracy When Answered |
|------------|----------:|----------------------:|
| Validation |     61.8% |                 79.8% |
| Test       |     55.0% |                 83.7% |

---

## Screenshots

### Web Application

| Home Page | Prediction Result |
|:---------:|:-----------------:|
| ![Home](screenshots/app_home.png) | ![Prediction](screenshots/app_prediction.png) |

| Uncertain Prediction | Invalid Upload |
|:--------------------:|:--------------:|
| ![Uncertain](screenshots/app_uncertain.png) | ![Invalid](screenshots/app_invalid.png) |

### Training Graphs

| Training Accuracy | Validation Accuracy |
|:-----------------:|:-------------------:|
| ![Training Accuracy](screenshots/training_accuracy.png) | ![Validation Accuracy](screenshots/validation_accuracy.png) |

| Training Loss | Validation Loss |
|:-------------:|:---------------:|
| ![Training Loss](screenshots/training_loss.png) | ![Validation Loss](screenshots/validation_loss.png) |

### Evaluation

| Sample Images | Confusion Matrix |
|:-------------:|:----------------:|
| ![Samples](screenshots/sample_images.png) | ![Confusion Matrix](screenshots/confusion_matrix.png) |

---

## Project Structure

```
Smart_Waste_Classification/
│
├── README.md                 # Project documentation
├── requirements.txt          # Python dependencies
├── preprocessing.py          # Shared image preprocessing (128x128, RGB)
├── prepare_data.py           # Step 1: Download, clean & split TrashNet
├── cnn_model.py              # Step 2: CNN architecture & augmentation
├── train.py                  # Step 3: Train the model
├── evaluate.py               # Step 4: Evaluate & generate graphs
├── app.py                    # Step 5: Streamlit web application
│
├── model/
│   └── waste_classifier.keras    # Pre-trained model (included)
│
├── dataset/
│   ├── train/                # Training images (70%)
│   ├── validation/           # Validation images (15%)
│   └── test/                 # Test images (15%)
│
├── results/
│   ├── classification_report.txt  # Per-class metrics
│   ├── metrics.json               # Full evaluation metrics
│   ├── history.csv                # Training history
│   ├── split_counts.csv           # Images per class per split
│   └── split_manifest.csv         # Complete file-to-split mapping
│
├── screenshots/              # App screenshots & training graphs
├── notebooks/
│   └── waste_classification.ipynb  # Google Colab notebook
│
└── report/
    ├── Final_Project_Report.docx
    ├── Presentation.pptx
    └── Viva_and_Code_Explanation.docx
```

---

## Installation & Setup

### Prerequisites

- Python 3.10–3.13 (64-bit, tested with 3.12)

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/abuhurairagondal2006/smart-waste-classification-.git
   ```

2. **Navigate to the project directory**
   ```bash
   cd smart-waste-classification-
   ```

3. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   ```
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the web application**
   ```bash
   streamlit run app.py
   ```

The trained model is included in `model/`, so no training is needed to run the app.

---

## Usage

### Web Application

1. Launch the app with `streamlit run app.py`
2. Upload a photo of a waste item (JPG, PNG, WEBP, or BMP)
3. View the prediction, confidence score, and recycling tip
4. Check the probability breakdown for all categories

### Retrain the Model (Optional)

```bash
python prepare_data.py    # Downloads TrashNet and splits it (requires Git)
python train.py           # Trains the CNN and saves the best model
python evaluate.py        # Generates metrics, graphs, and reports
```

> **Note**: Retraining produces slightly different numbers each time. Update the report and slides afterwards.

---

## Google Colab

1. Upload `notebooks/waste_classification.ipynb` to [Google Colab](https://colab.research.google.com)
2. Go to **Runtime → Run all** (a GPU runtime is recommended)
3. The last cell downloads the trained model
4. If the app cannot load a Colab-trained model, install the TensorFlow version printed in the first cell

---

## Technologies Used

| Technology     | Purpose                          |
|----------------|----------------------------------|
| Python 3.12    | Programming language             |
| TensorFlow 2.22 | Deep learning framework        |
| Keras 3.16     | High-level neural network API    |
| Streamlit 1.69 | Web application framework       |
| NumPy          | Numerical computations           |
| Pandas         | Data manipulation                |
| Matplotlib     | Plotting training curves         |
| Seaborn        | Confusion matrix visualization   |
| scikit-learn   | Classification metrics           |
| Pillow         | Image loading and preprocessing  |
| Jupyter        | Interactive notebook support     |

---

## License

The dataset (TrashNet) is provided under the **MIT License** by Gary Thung and Mindy Yang.
