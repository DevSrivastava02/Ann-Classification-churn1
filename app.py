# Import libraries
import streamlit as st
import pandas as pd

import tensorflow as tf

import pickle


# Load the trained model
model = tf.keras.models.load_model('model.h5')

# Load the OneHotEncoder (Geography)
with open('encoder_one_hot.pkl', 'rb') as file:
    encoder_geo = pickle.load(file)

# Load the LabelEncoder (Gender)
with open('Label_Encoder.pkl', 'rb') as file:
    gender_encoder = pickle.load(file)

# Load the StandardScaler
with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Streamlit UI
st.title("Customer Churn Prediction")

# User Inputs
geography = st.selectbox("Geography", encoder_geo.categories_[0])
gender = st.selectbox("Gender", gender_encoder.classes_)   # Correct
age = st.slider("Age", 18, 100)
balance = st.number_input("Balance", min_value=0.0)
credit_score = st.number_input("Credit Score", min_value=0)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0)
tenure = st.slider("Tenure", 0, 10)
num_of_products = st.slider("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

# Prepare input data
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [gender_encoder.transform([gender])[0]],   # FIXED encoding
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# One hot encode Geography
geo_encoded = encoder_geo.transform([[geography]]).toarray()
geo_df = pd.DataFrame(
    geo_encoded,
    columns=encoder_geo.get_feature_names_out(['Geography'])
)

# Combine data
input_data = pd.concat([input_data.reset_index(drop=True), geo_df], axis=1)

# Scale the data
input_scaled = scaler.transform(input_data)    # FIXED transform spelling

# Predict
prediction = model.predict(input_scaled)
prediction_prob = prediction[0][0]

# Output
st.write(f"### Churn Probability: **{prediction_prob:.4f}**")

if prediction_prob > 0.5:
    st.error("🚨 **The customer is likely to churn.**")
else:
    st.success("✅ **The customer is not likely to churn.**")
