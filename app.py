import streamlit as st
import torch
import torch.nn as nn
import joblib
import numpy as np


# 1. Recreate the exact same model architecture used in training.
#    PyTorch needs the class definition to know how to rebuild the
#    model before loading the saved weights into it.
class ANN(nn.Module):
    def __init__(self, n_input_features):
        super(ANN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(n_input_features, 6),
            nn.ReLU(),
            nn.Linear(6, 6),
            nn.ReLU(),
            nn.Linear(6, 1)
        )

    def forward(self, x):
        return self.model(x)

# 2. Load the trained model and scaler once, and cache them so they
#    aren't reloaded from disk on every button click / rerun.
@st.cache_resource
def load_model_and_scaler():
    scaler = joblib.load("scaler.pkl")

    model = ANN(n_input_features=4)   # AT, V, AP, RH
    model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
    model.eval()   # inference mode

    return model, scaler


model, feature_scaler = load_model_and_scaler()

# 3. Page layout
st.set_page_config(page_title="Power Plant Energy Predictor", page_icon="⚡")

st.title("⚡ Power Plant Energy Output Predictor")
st.write(
    "Enter the plant's sensor readings below to predict the net hourly "
    "electrical energy output (PE) using the trained ANN model."
)

st.divider()

# 4. Input widgets for the four features.
#    Default values and ranges are set close to typical values in the
#    UCI Combined Cycle Power Plant dataset — adjust if your data differs.

col1, col2 = st.columns(2)

with col1:
    ambient_temp = st.number_input(
        "Ambient Temperature - AT (°C)", min_value=-10.0, max_value=50.0, value=20.0, step=0.1
    )
    exhaust_vacuum = st.number_input(
        "Exhaust Vacuum - V (cm Hg)", min_value=20.0, max_value=90.0, value=50.0, step=0.1
    )

with col2:
    ambient_pressure = st.number_input(
        "Ambient Pressure - AP (millibar)", min_value=980.0, max_value=1040.0, value=1013.0, step=0.1
    )
    relative_humidity = st.number_input(
        "Relative Humidity - RH (%)", min_value=0.0, max_value=100.0, value=60.0, step=0.1
    )

st.divider()

# 5. Predict button
if st.button("Predict Energy Output", type="primary"):
    # Build a single-row array in the SAME column order used during training: AT, V, AP, RH
    raw_input = np.array([[ambient_temp, exhaust_vacuum, ambient_pressure, relative_humidity]])

    # Apply the same scaling used in training (fit on training data, not re-fit here)
    scaled_input = feature_scaler.transform(raw_input)

    # Convert to tensor and run inference
    input_tensor = torch.tensor(scaled_input, dtype=torch.float32)

    with torch.no_grad():
        predicted_pe = model(input_tensor).item()

    st.success(f"Predicted Net Energy Output (PE): **{predicted_pe:.2f} MW**")
