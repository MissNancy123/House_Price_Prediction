import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("house_price_model.pkl")

# App title
st.title("🏠 House Price Prediction App")

# Sidebar for user input
st.sidebar.header("Enter House Details")

def user_input_features():
    OverallQual = st.sidebar.slider("Overall Quality (1-10)", 1, 10, 5)
    GrLivArea = st.sidebar.number_input("Above Ground Living Area (sq ft)", 300, 10000, 1500)
    GarageCars = st.sidebar.slider("Garage Cars Capacity", 0, 5, 1)
    TotalBsmtSF = st.sidebar.number_input("Total Basement Area (sq ft)", 0, 5000, 800)
    FullBath = st.sidebar.slider("Full Bathrooms", 0, 5, 2)
    YearBuilt = st.sidebar.number_input("Year Built", 1800, 2025, 2000)
    
    data = {
        "OverallQual": OverallQual,
        "GrLivArea": GrLivArea,
        "GarageCars": GarageCars,
        "TotalBsmtSF": TotalBsmtSF,
        "FullBath": FullBath,
        "YearBuilt": YearBuilt
    }
    
    features = pd.DataFrame(data, index=[0])
    return features

# Get user input
input_df = user_input_features()

# Display user input
st.subheader("User Input Parameters")
st.write(input_df)

# Prediction
prediction = model.predict(input_df)
st.subheader("Predicted House Price")
st.write(f"💰 ${prediction[0]:,.2f}")