import streamlit as st
import pandas as pd
import joblib

# Load the saved model, scaler, encoder, and column names
model = joblib.load("random_forest_model.pkl")  # Load the trained model
scaler = joblib.load("scaler.pkl")  # Load the scaler
encoder = joblib.load("encoder.pkl")  # Load the encoder (e.g., OneHotEncoder)
columns = joblib.load("columns.pkl")  # Load the column names used during training

# Streamlit app title
st.title("🔥 Calorie Burn Prediction App")

# Collect user input
age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ['male', 'female'])  # 'male' or 'female'
height = st.number_input("Height", 0, 300, 165)
weight = st.number_input("Weight", 1, 189, 72)
duration = st.number_input("Exercise Duration", 1, 300, 76)
heart_rate = st.number_input("Heart Rate", 30, 200, 69)
body_temp = st.number_input("Body Temperature", 34.0, 44.0, 40.2)

# Encode gender as two columns ('male', 'female')
if sex == 'male':
    male = 1
    female = 0
elif sex == 'female':
    male = 0
    female = 1

# Create the input dictionary
input_dict = {
    "Age": age,
    "Height": height,
    "Weight": weight,
    "Duration": duration,
    "Heart_Rate": heart_rate,
    "Body_Temp": body_temp,
    "male": male,  # Add encoded gender values
    "female": female
}

# Create input DataFrame
input_df = pd.DataFrame([input_dict])

# Apply the scaler to numeric features (same scaling as during training)
numeric_features = input_df[['Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp']]
scaled_numeric_features = scaler.transform(numeric_features)

# Create the final input DataFrame with scaled numeric features and encoded gender
input_df = pd.DataFrame(scaled_numeric_features, columns=['Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp'])
input_df['male'] = male
input_df['female'] = female

# Ensure the input columns match the columns used during training
for col in columns:
    if col not in input_df.columns:
        input_df[col] = 0  # Add missing columns as zero

# Reorder columns to match the training data
input_df = input_df[columns]

# Make the prediction
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted calories burned: {prediction:.2f} kcal")
