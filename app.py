import streamlit as st
import numpy as np
import pandas as pd
from tensorflow import keras

st.set_page_config(page_title="GRU - Sequence Forecasting", layout="centered")
st.title("⚙️ Gated Recurrent Unit (GRU)")
st.markdown("Forecast a noisy cosine wave sequence using a GRU network.")

SEQ_LEN = 15


@st.cache_resource
def load_data_and_train():
    t = np.arange(0, 200)
    series = np.cos(0.15 * t) + np.random.normal(0, 0.1, len(t))

    X, Y = [], []
    for i in range(len(series) - SEQ_LEN):
        X.append(series[i:i + SEQ_LEN])
        Y.append(series[i + SEQ_LEN])
    X, Y = np.array(X).reshape(-1, SEQ_LEN, 1), np.array(Y)

    model = keras.Sequential([
        keras.layers.GRU(32, activation="tanh", input_shape=(SEQ_LEN, 1)),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(X, Y, epochs=10, verbose=0, batch_size=16)
    return model, series, history.history["loss"][-1]


with st.spinner("Training GRU..."):
    model, series, final_loss = load_data_and_train()

# ----------------------------------------------------------------------
# 1. Dataset Preview
# ----------------------------------------------------------------------
st.header("📊 Dataset Preview")
st.markdown("The model is trained on a noisy cosine wave sequence:")
st.line_chart(pd.DataFrame({"value": series}))
st.dataframe(pd.DataFrame({"value": series}).head(5), use_container_width=True)

# ----------------------------------------------------------------------
# 2. Model Training
# ----------------------------------------------------------------------
st.header("🏋️ Model Training")
st.success(f"GRU trained successfully! Final training loss (MSE): {final_loss:.5f}")

# ----------------------------------------------------------------------
# 3. Output - Old Data vs New Data Comparison
# ----------------------------------------------------------------------
st.header("🔮 Output")
st.markdown("Compare the **historical series** (old data) with the model's **forecasted future values** (new data).")

n_future = st.slider("Number of future steps to forecast:", 5, 50, 20)

seed = list(series[-SEQ_LEN:])
preds = []
for _ in range(n_future):
    inp = np.array(seed[-SEQ_LEN:]).reshape(1, SEQ_LEN, 1)
    pred = model.predict(inp, verbose=0)[0][0]
    preds.append(pred)
    seed.append(pred)

col1, col2 = st.columns(2)
with col1:
    st.subheader("📁 Old Data (Historical)")
    st.line_chart(pd.DataFrame({"value": series[-100:]}))
with col2:
    st.subheader("🆕 New Data (Forecast)")
    st.line_chart(pd.DataFrame({"value": preds}))

st.markdown("**Combined view (historical + forecast):**")
combined = pd.DataFrame({
    "Historical": list(series) + [np.nan] * n_future,
    "Forecast": [np.nan] * len(series) + preds,
})
st.line_chart(combined)
