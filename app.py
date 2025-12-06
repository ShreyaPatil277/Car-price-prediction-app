import streamlit as st
import pandas as pd
import joblib
import base64

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="centered")

# -----------------------------
# 1. Set background image
# -----------------------------
def set_bg_local(image_file):
    """
    Set a local image as background.
    """
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
        background-image: url("data:image/png;base64,{encoded}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg_local("img1.jpg")  # your local image file (png/jpg)

# -----------------------------
# 2. Load model, feature columns, and encoders
# -----------------------------
model = joblib.load("car_price_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

le_brand = joblib.load("le_brand.pkl")
le_fuel = joblib.load("le_fuel.pkl")
le_seller_type = joblib.load("le_seller_type.pkl")
le_transmission = joblib.load("le_transmission.pkl")
le_owner = joblib.load("le_owner.pkl")

# -----------------------------
# 3. Input form in semi-transparent container
# -----------------------------
st.markdown(
    """
    <div style="background-color: rgba(255,255,255,0.85); padding: 20px; border-radius: 15px;">
    """,
    unsafe_allow_html=True
)

st.title("Car Price Prediction 🚗")

# User inputs
brand_input = st.selectbox("Brand", le_brand.classes_)
fuel_input = st.selectbox("Fuel Type", le_fuel.classes_)
seller_type_input = st.selectbox("Seller Type", le_seller_type.classes_)
transmission_input = st.selectbox("Transmission", le_transmission.classes_)
owner_input = st.selectbox("Owner Type", le_owner.classes_)

name_input = st.text_input("Car Name (for info, brand is enough)", value=brand_input)
year_input = st.number_input("Year", min_value=1990, max_value=2025, value=2018)
km_driven_input = st.number_input("KM Driven", min_value=0, max_value=1000000, value=50000)
mileage_input = st.number_input("Mileage (km/ltr/kg)", min_value=1.0, max_value=100.0, value=18.0)
engine_input = st.number_input("Engine (CC)", min_value=500, max_value=10000, value=2000)

# -----------------------------
# 4. Process inputs
# -----------------------------
brand_enc = le_brand.transform([brand_input])[0]
fuel_enc = le_fuel.transform([fuel_input])[0]
seller_type_enc = le_seller_type.transform([seller_type_input])[0]
transmission_enc = le_transmission.transform([transmission_input])[0]
owner_enc = le_owner.transform([owner_input])[0]

input_data = pd.DataFrame([{
    "brand": brand_enc,
    "year": year_input,
    "km_driven": km_driven_input,
    "fuel": fuel_enc,
    "seller_type": seller_type_enc,
    "transmission": transmission_enc,
    "owner": owner_enc,
    "mileage(km/ltr/kg)": mileage_input,
    "engine": engine_input
}])

# Align with training columns
input_data = input_data.reindex(columns=feature_columns, fill_value=0)

# -----------------------------
# 5. Predict
# -----------------------------
if st.button("Predict Price"):
    price = model.predict(input_data)[0]
    price_k = price / 1000
    st.success(f"Predicted Price: ₹ {price_k:,.0f}k")

st.markdown("</div>", unsafe_allow_html=True)
