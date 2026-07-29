
# <center>  **⚡ Power Plant Energy Output Predictor** </center>

### A PyTorch ANN for Combined-Cycle Power Plant Energy Regression, deployed with Streamlit

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ANN-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-Preprocessing-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## 📌 Overview

This project implements an **Artificial Neural Network (ANN)** in PyTorch to solve a **regression problem**: predicting the **net hourly electrical energy output (PE)** of a combined-cycle power plant from four ambient sensor readings.

It includes:
- A fully documented **Jupyter notebook** covering the entire ML pipeline — from raw data to a trained, evaluated model.
- A **Streamlit web app** that loads the trained model and lets you make real-time predictions from a simple UI.

---

## 🗂️ Dataset

The model is trained on the **Combined Cycle Power Plant (CCPP)** dataset, containing hourly average ambient measurements.

| Column | Description                          | Role    |
|--------|---------------------------------------|---------|
| `AT`   | Ambient Temperature (°C)              | Feature |
| `V`    | Exhaust Vacuum (cm Hg)                | Feature |
| `AP`   | Ambient Pressure (millibar)           | Feature |
| `RH`   | Relative Humidity (%)                 | Feature |
| `PE`   | Net hourly electrical energy output (MW) | **Target** |

> Place `powerplant.csv` in the project root before running the notebook.

---

## 🧠 Model Architecture

A simple, fully connected feed-forward network:

```
Input (4 features)
      │
      ▼
Linear(4 → 6) → ReLU
      │
      ▼
Linear(6 → 6) → ReLU
      │
      ▼
Linear(6 → 1)
      │
      ▼
Predicted PE
```

- **Loss function:** Mean Squared Error (MSE)
- **Optimizer:** Adam
- **Feature scaling:** `StandardScaler` (fit on training data only)
- **Checkpointing:** best model (lowest validation loss) saved automatically during training

---

## 📁 Project Structure

```
├── data_preprocessing_and_model_training.ipynb      # Full training pipeline: EDA → preprocessing → training → evaluation
├── app.py                     # Streamlit app for real-time predictions
├── requirements.txt           # Python dependencies
├── powerplant.csv             # Dataset (not included — add your own)
├── best_model.pt              # Saved model weights (generated after training)
├── scaler.pkl                 # Saved StandardScaler (generated after training)
└── README.md                  # You are here
```

---

## 🚀 Getting Started

### 1. Clone / download the project files
Make sure `ann_model_fixed.ipynb`, `app.py`, `requirements.txt`, and `powerplant.csv` are all in the same folder.

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
Open `ann_model_fixed.ipynb` (locally or in **Google Colab**) and run all cells. This will:
- Load and preprocess `powerplant.csv`
- Train the ANN for 100 epochs, tracking train/validation loss
- Save the best-performing weights to `best_model.pt`
- Save the fitted scaler to `scaler.pkl`
- Report final MSE and R² score on the test set

### 4. Launch the prediction app
Once `best_model.pt` and `scaler.pkl` exist in the project folder:
```bash
streamlit run app.py
```
This opens a browser UI where you can input `AT`, `V`, `AP`, `RH` and instantly get a predicted `PE` value.

---

## 🖥️ App Preview

The Streamlit app provides:
- Clean numeric input fields for all four features, with sensible default ranges
- A single **"Predict Energy Output"** button
- An instant prediction displayed in MW

---

## 📊 Evaluation Metrics

The notebook reports the following once training completes:
- **Training MSE** and **Testing MSE** — to check for overfitting
- **R² Score** — fraction of variance in `PE` explained by the model

*(Exact values depend on your dataset and training run — check the notebook output after training.)*

---

## 🛠️ Tech Stack

| Purpose              | Tool/Library     |
|-----------------------|------------------|
| Modeling               | PyTorch          |
| Data handling           | pandas, numpy    |
| Preprocessing            | scikit-learn     |
| Visualization             | matplotlib      |
| Model persistence           | joblib, torch.save |
| Web app                       | Streamlit       |

---

## 🔮 Possible Improvements

- Hyperparameter tuning (learning rate, hidden layer sizes, epochs)
- Early stopping to avoid unnecessary training epochs
- Cross-validation for a more robust performance estimate
- Batch prediction support (CSV upload) in the Streamlit app
- Deploy the app publicly (Streamlit Community Cloud, Hugging Face Spaces, etc.)

---

## 📄 License

This project is released under the [MIT License](https://opensource.org/licenses/MIT) — feel free to use, modify, and share.

---

## 🙋 Acknowledgements

Dataset: [UCI Machine Learning Repository — Combined Cycle Power Plant Data Set](https://archive.ics.uci.edu/ml/datasets/combined+cycle+power+plant)
