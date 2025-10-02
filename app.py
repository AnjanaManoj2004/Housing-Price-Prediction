import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the saved model
model = joblib.load("house_price_model.pkl")
model_features = joblib.load("model_features.pkl")

st.title("🏡 Melbourne House Price Prediction")

st.write("Enter property details below to get a price prediction:")

# User inputs
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=5, value=2)
car_spaces = st.number_input("Car Spaces", min_value=0, max_value=5, value=1)
land_size = st.number_input("Land Size (sqm)", min_value=0, max_value=2000, value=500)

# Property Type
property_type = st.selectbox("Property Type", ["House", "Unit", "Townhouse", "Apartment", "Flat"])

# Suburb
suburb = st.selectbox("Suburb", ["Burwood", "Bayswater", "Richmond"])

input_data = {
    "Bedrooms": [bedrooms],
    "Bathrooms": [bathrooms],
    "Car Spaces": [car_spaces],
    "Land Size (sqm)": [land_size],
    "Price_per_sqm": [0 if land_size == 0 else 0],  
    "Large_Block": [1 if land_size > 600 else 0],
    "Suburb_Burwood": [1 if suburb == "Burwood" else 0],
    "Suburb_Richmond": [1 if suburb == "Richmond" else 0],
    "Property Type_House": [1 if property_type == "House" else 0],
    "Property Type_Townhouse": [1 if property_type == "Townhouse" else 0],
    "Property Type_Unit": [1 if property_type == "Unit" else 0],
    "Property Type_Flat": [1 if property_type == "Flat" else 0],
}

df_input = pd.DataFrame(input_data)
df_input = df_input.reindex(columns=model_features, fill_value=0)

# Prediction
if st.button("Predict Price"):
    prediction = model.predict(df_input)[0]
    st.success(f"Estimated Price: ${prediction:,.0f}")
