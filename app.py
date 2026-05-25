import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(
    page_title="Wine Quality Prediction using SVR",
    page_icon="🍷",
    layout="wide"
)

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    color: #00BFFF;
    text-align: center;
}

.stButton>button {
    background-color: #00BFFF;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}

</style>
""", unsafe_allow_html=True)

st.title("🍷 Wine Quality Prediction using SVR")

st.write("Predict wine quality score using Support Vector Regression.")

df = pd.read_csv("wine_quality.csv")

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

st.subheader("📊 Dataset Overview")

col1, col2 = st.columns(2)

with col1:
    st.dataframe(df.head())

with col2:
    st.info(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

st.subheader("📈 Wine Quality Distribution")

fig, ax = plt.subplots()

df["quality"].hist(ax=ax)

ax.set_xlabel("Wine Quality")
ax.set_ylabel("Frequency")

st.pyplot(fig)

X = df.drop("quality", axis=1)
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SVR(kernel='rbf')

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("🤖 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("R² Score", f"{r2:.4f}")

with col2:
    st.metric("MSE", f"{mse:.4f}")

st.subheader("📉 Actual vs Predicted")

fig2, ax2 = plt.subplots()

ax2.scatter(y_test, y_pred)

ax2.set_xlabel("Actual Quality")
ax2.set_ylabel("Predicted Quality")

st.pyplot(fig2)

st.subheader("🧪 Predict Wine Quality")

col1, col2, col3 = st.columns(3)

with col1:
    fixed_acidity = st.number_input("Fixed Acidity", 0.0, 20.0, 7.4)
    volatile_acidity = st.number_input("Volatile Acidity", 0.0, 2.0, 0.7)
    citric_acid = st.number_input("Citric Acid", 0.0, 2.0, 0.0)
    residual_sugar = st.number_input("Residual Sugar", 0.0, 20.0, 1.9)

with col2:
    chlorides = st.number_input("Chlorides", 0.0, 1.0, 0.076)
    free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", 0.0, 100.0, 11.0)
    total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", 0.0, 300.0, 34.0)
    density = st.number_input("Density", 0.0, 2.0, 0.9978)

with col3:
    ph = st.number_input("pH", 0.0, 10.0, 3.51)
    sulphates = st.number_input("Sulphates", 0.0, 5.0, 0.56)
    alcohol = st.number_input("Alcohol", 0.0, 20.0, 9.4)

if st.button("Predict Quality"):

    input_data = np.array([[
        fixed_acidity,
        volatile_acidity,
        citric_acid,
        residual_sugar,
        chlorides,
        free_sulfur_dioxide,
        total_sulfur_dioxide,
        density,
        ph,
        sulphates,
        alcohol
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    st.subheader("🎯 Prediction Result")

    st.success(f"Predicted Wine Quality: {prediction:.2f}")

st.markdown("---")

st.markdown(
    "<center>Made with ❤️ using Streamlit and SVR</center>",
    unsafe_allow_html=True
)
