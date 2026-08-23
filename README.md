# 🩺 Early Breast Abnormality Screening Using Thermography

## Bilateral Asymmetry-Aware Deep Learning with a Virtual Wearable Thermal Grid (VWTG)

A deep learning-based framework for **early breast abnormality screening using infrared thermography images**. The project combines **deep visual features from a CNN** with structured thermal and physiological features extracted using a **Virtual Wearable Thermal Grid (VWTG)**.

The proposed **CNN–MLP fusion architecture** aims to capture both global visual patterns and localized thermal characteristics such as temperature variation, hotspots, asymmetry, and heterogeneity.

> **Note:** This project is intended as a research/academic screening-support system and is **not a medical diagnostic tool**.

---

## 📌 Overview

Breast cancer is one of the major health challenges affecting women worldwide. Early detection can significantly improve treatment outcomes, but conventional screening methods such as mammography can be expensive, involve ionizing radiation, and may have limitations in resource-constrained environments.

Infrared thermography provides a **non-contact, radiation-free approach** that captures thermal patterns associated with physiological activity.

However, automatically detecting abnormalities from thermograms is challenging because the relevant temperature differences can be subtle and vary between individuals.

This project addresses this limitation by combining:

* 🖼️ **CNN-based deep image features**
* 🌡️ **Localized VWTG thermal features**
* ⚖️ **Bilateral thermal asymmetry**
* 🔥 **Hotspot characteristics**
* 📊 **Thermal heterogeneity**
* 🧠 **MLP-based feature fusion**

---

# 🎯 Objectives

The main objectives of this project are:

1. Develop a low-cost and radiation-free breast abnormality screening approach.
2. Extract localized thermal information using a **16 × 16 Virtual Wearable Thermal Grid**.
3. Capture bilateral temperature differences between breast regions.
4. Combine handcrafted physiological features with automatically learned CNN features.
5. Address class imbalance using oversampling and data augmentation.
6. Evaluate the model using clinically relevant classification metrics.
7. Develop a computationally efficient approach suitable for resource-constrained healthcare environments.

---

# 🧠 Proposed Approach

The overall pipeline is:

```text
                Thermal Image
                     │
                     ▼
             Image Preprocessing
                     │
          ┌──────────┴──────────┐
          │                     │
          ▼                     ▼
     CNN Branch              VWTG
          │                     │
          │              16 × 16 Grid
          │                     │
          │              Thermal Features
          │                     │
          │              Physiological Indices
          │                     │
          ▼                     ▼
      Deep Features        Structured Features
          │                     │
          └──────────┬──────────┘
                     ▼
              Feature Fusion
                     │
                     ▼
                    MLP
                     │
                     ▼
            Binary Classification
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
       Normal                 Sick
```

---

# 📂 Dataset

The project uses the **Breast Cancer Detection Using Thermography (DMR-IR)** dataset obtained from Kaggle.

The dataset contains:

| Class   | Number of Images |
| ------- | ---------------: |
| Normal  |              162 |
| Sick    |              100 |
| Unknown |              100 |

The **Unknown** class is excluded from model training.

Therefore, model development focuses on:

* **Normal**
* **Sick**

Since the classes are imbalanced, oversampling and augmentation are applied during training.

---

# 🖼️ Image Preprocessing

Each thermal image undergoes the following preprocessing steps:

### 1. Grayscale Conversion

Thermographic images are converted into grayscale representations.

### 2. Image Resizing

All images are resized to:

```text
256 × 256 pixels
```

This ensures a consistent input size for the CNN.

### 3. Pixel Normalization

Pixel intensity values are normalized to:

```text
[0, 1]
```

### 4. VWTG Grid Generation

Each image is divided into:

```text
16 × 16 grid
```

resulting in:

```text
256 grid cells
```

This allows the model to analyze thermal patterns at a localized level rather than relying only on the overall image.

---

# 🌡️ Virtual Wearable Thermal Grid (VWTG)

The **Virtual Wearable Thermal Grid (VWTG)** is one of the key components of the proposed framework.

Instead of treating the thermogram only as a complete image, the image is divided into **256 smaller regions**.

For every grid cell, the following features are extracted:

* Mean temperature
* Maximum temperature
* Standard deviation
* Hotspot count

These features provide information about the thermal behavior of individual regions.

---

# 📊 Physiological Thermal Features

In addition to the cell-level features, three global physiological descriptors are calculated.

### Thermal Asymmetry Index (TAI)

Measures temperature differences between corresponding regions of the left and right breast.

```text
TAI → Bilateral thermal difference
```

This is important because abnormal physiological activity can result in asymmetric thermal patterns.

### Hotspot Spread Score (HSS)

Measures how widely thermal hotspots are distributed across the image.

```text
HSS → Spatial distribution of hotspots
```

### Heterogeneity Index (HI)

Represents the overall irregularity of thermal patterns.

```text
HI → Thermal pattern irregularity
```

The cell-level features and physiological descriptors are combined into a:

```text
1029-dimensional feature vector
```

---

# 🧠 CNN–MLP Fusion Architecture

The proposed model contains two parallel branches.

## 1. CNN Branch

The CNN receives the preprocessed thermogram image.

It learns:

* Spatial patterns
* Texture information
* Local thermal structures
* Global visual representations

The CNN automatically learns useful image features without requiring them to be manually specified.

---

## 2. MLP Branch

The VWTG feature vector is passed through a **Multilayer Perceptron (MLP)**.

The MLP processes structured information such as:

* Regional temperature statistics
* Hotspot characteristics
* Thermal asymmetry
* Thermal heterogeneity

The VWTG features are scaled before being provided to the MLP.

---

## 3. Feature Fusion

The outputs of the CNN and MLP branches are concatenated.

```text
CNN Features
     │
     ├──────────────┐
     │              │
     │          Concatenation
     │              │
VWTG + MLP ─────────┘
                    │
                    ▼
            Fully Connected Layers
                    │
                    ▼
                 Sigmoid
                    │
                    ▼
            Normal / Sick
```

This allows the model to combine:

**What the image looks like**

with

**What the thermal statistics indicate**

---

# ⚙️ Training Strategy

The model uses several techniques to improve generalization and handle the imbalanced dataset.

### Data Augmentation

Augmentation includes:

* Rotation
* Horizontal/vertical flipping

These transformations increase training diversity and help address class imbalance.

### Feature Scaling

The VWTG tabular features are scaled before being passed to the MLP branch.

### Optimizer

The model is trained using:

```text
Adam
```

with an initial learning rate of:

```text
1 × 10⁻⁴
```

### Early Stopping

Early stopping is used to reduce overfitting and stop training when validation performance stops improving.

### ReduceLROnPlateau

The learning rate is reduced when validation performance reaches a plateau.

### Model Checkpointing

The best-performing model is saved during training.

---

# 📏 Evaluation Metrics

The model is evaluated using:

* Accuracy
* Precision
* Recall / Sensitivity
* Specificity
* F1-score
* ROC-AUC
* Balanced Accuracy
* Confusion Matrix

**Youden's J statistic** is used to determine the optimal classification threshold.

This is particularly useful because the dataset contains class imbalance.

---

# 📈 Results

The proposed CNN–MLP fusion model achieved the following results on the held-out test set:

| Metric               |     Result |
| -------------------- | ---------: |
| Test Accuracy        | **85.00%** |
| Test AUC             | **0.8107** |
| Precision            | **0.8462** |
| Recall / Sensitivity | **0.7333** |
| Specificity          | **0.9200** |
| F1 Score             | **0.7857** |
| Balanced Accuracy    | **0.8267** |

### Confusion Matrix

|                   | Predicted Normal | Predicted Sick |
| ----------------- | ---------------: | -------------: |
| **Actual Normal** |               23 |              2 |
| **Actual Sick**   |                4 |             11 |

The results indicate that the model achieves particularly strong **specificity**, while combining CNN features with VWTG physiological descriptors improves the overall balanced performance compared with image-only approaches.

---

# 💡 Why VWTG + CNN?

A conventional CNN primarily learns features directly from image pixels.

However, thermal abnormalities can involve subtle:

* Temperature differences
* Local hotspots
* Left-right asymmetry
* Regional irregularities

The proposed approach explicitly provides these characteristics to the model through VWTG features.

Therefore:

```text
CNN
↓
Learns visual/texture patterns

VWTG
↓
Captures localized thermal + physiological patterns

CNN + VWTG
↓
More comprehensive representation
```

This combination improves interpretability and allows domain-relevant thermal information to complement automatically learned visual features.

---

# 🛠️ Technologies Used

| Technology             | Purpose                         |
| ---------------------- | ------------------------------- |
| **Python**             | Main programming language       |
| **TensorFlow / Keras** | Deep learning model development |
| **Scikit-learn**       | Preprocessing and evaluation    |
| **NumPy**              | Numerical computation           |
| **Pandas**             | Data processing                 |
| **OpenCV / PIL**       | Image processing                |
| **Matplotlib**         | Visualization                   |
| **Kaggle GPU**         | Model training                  |
| **NVIDIA Tesla T4**    | GPU acceleration                |

---

# 📁 Suggested Project Structure

```text
breast-thermography-vwtg/
│
├── dataset/
│   ├── Normal/
│   └── Sick/
│
├── preprocessing/
│   └── preprocessing.py
│
├── features/
│   └── vwtg_features.py
│
├── models/
│   ├── cnn_model.py
│   ├── mlp_model.py
│   └── fusion_model.py
│
├── training/
│   └── train.py
│
├── evaluation/
│   └── evaluate.py
│
├── results/
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/breast-thermography-vwtg.git
cd breast-thermography-vwtg
```

Install the required dependencies:

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib pillow
```

If using a GPU-enabled environment, configure TensorFlow according to the available CUDA/GPU environment.

---

# ▶️ Running the Project

### Step 1 — Prepare the Dataset

Place the DMR-IR thermography images into the appropriate dataset directories.

### Step 2 — Preprocess Images

Run the preprocessing pipeline to:

* Convert images to grayscale
* Resize them to 256 × 256
* Normalize pixel values
* Generate the VWTG grid

### Step 3 — Extract VWTG Features

Generate the localized thermal descriptors and physiological indices.

### Step 4 — Train the Model

Train the CNN–MLP fusion architecture using the augmented training data.

### Step 5 — Evaluate

Evaluate the trained model using:

```text
Accuracy
Precision
Recall
Specificity
F1-score
ROC-AUC
Balanced Accuracy
Confusion Matrix
```

---

# 🔬 Experimental Environment

The experiments described in the paper were conducted using:

```text
Environment: Kaggle
GPU: NVIDIA Tesla T4
Framework: TensorFlow / Keras
Language: Python
```

---

# 🎓 Research Contribution

The major contribution of this project is the integration of **localized thermal analysis and deep visual learning**.

Rather than depending exclusively on image-level CNN features, the proposed approach explicitly models:

* Bilateral thermal asymmetry
* Local temperature statistics
* Hotspot distribution
* Thermal heterogeneity

These features are then fused with CNN-derived visual representations through an MLP-based fusion architecture.

---

# 🔮 Future Scope

Future improvements proposed in the research include:

* Training on larger thermography datasets
* Using more diverse patient populations
* Exploring more complex deep learning architectures
* Improving sensitivity for abnormal cases
* Investigating additional physiological thermal descriptors
* Developing more robust multi-view thermography analysis
* Further optimizing the model for resource-constrained healthcare environments

---

# ⚠️ Disclaimer

This project is intended for **academic research and experimental screening support**.

The model should **not be used as a standalone diagnostic system**. Thermography-based predictions require appropriate clinical evaluation and should not replace professional medical examination or established diagnostic procedures.

---

# 👩‍💻 Authors

**Devananda T C**
School of Computing
Amrita Vishwa Vidyapeetham, Kollam, India

**Keerthana Nellyeri**
School of Computing
Amrita Vishwa Vidyapeetham, Kollam, India

**Pavithra Rajeev**
School of Computing
Amrita Vishwa Vidyapeetham, Kollam, India

---

# 📚 Reference

This README is based on the project paper:

> **“Early Breast Cancer Screening Using Bilateral Asymmetry–Aware Deep Learning on Thermography Images with a Virtual Wearable Thermal Grid (VWTG)”**

The methodology, dataset description, VWTG feature design, CNN–MLP fusion approach, and reported evaluation results are based on the uploaded paper.
