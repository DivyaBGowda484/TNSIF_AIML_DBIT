# This code should be saved as app.py in the same directory as random_forest_model.pkl and heart_disease_dataset.csv
# To run the app, open your terminal in that directory and type:
# streamlit run app.py

import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# Load the trained model
try:
    with open('random_forest_model.pkl', 'rb') as file:
        loaded_model = pickle.load(file)
except FileNotFoundError:
    st.error("Error: 'random_forest_model.pkl' not found. Make sure the model file is in the same directory.")
    loaded_model = None # Set loaded_model to None to prevent further errors

# Load the original dataset to get the scaler fit
try:
    df = pd.read_csv('heart_disease_dataset.csv')
    # Prepare features and target (same as in the notebook)
    X = df.drop('heart_disease', axis=1)
    # Initialize and fit the scaler
    scaler = StandardScaler()
    scaler.fit(X) # Fit the scaler on the original data
except FileNotFoundError:
    st.error("Error: 'heart_disease_dataset.csv' not found. Make sure the dataset file is in the same directory.")
    scaler = None # Set scaler to None to prevent further errors
except Exception as e:
    st.error(f"Error loading or processing dataset: {e}")
    scaler = None


st.title('Heart Disease Prediction App')
st.write('Enter patient details to predict the likelihood of heart disease.')

# Create input fields for each feature
# You can customize the input types (e.g., st.number_input, st.selectbox)
age = st.slider('Age', 18, 100, 50)
sex = st.selectbox('Sex', [0, 1], format_func=lambda x: 'Female' if x == 0 else 'Male')
chest_pain_type = st.selectbox('Chest Pain Type', [0, 1, 2, 3])
resting_blood_pressure = st.number_input('Resting Blood Pressure', 50, 200, 120)
cholesterol = st.number_input('Cholesterol', 100, 600, 200)
fasting_blood_sugar = st.selectbox('Fasting Blood Sugar > 120 mg/dl', [0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
resting_ecg = st.selectbox('Resting ECG Results', [0, 1, 2])
max_heart_rate = st.number_input('Maximum Heart Rate Achieved', 50, 220, 150)
exercise_induced_angina = st.selectbox('Exercise Induced Angina', [0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
st_depression = st.number_input('ST Depression induced by exercise relative to rest', 0.0, 6.0, 1.0)
st_slope = st.selectbox('Slope of the peak exercise ST segment', [0, 1, 2])
num_major_vessels = st.selectbox('Number of major vessels colored by fluoroscopy', [0, 1, 2, 3])
thalassemia = st.selectbox('Thalassemia', [0, 1, 2, 3])

# Create a DataFrame from input values
input_data = pd.DataFrame([[
    age, sex, chest_pain_type, resting_blood_pressure, cholesterol,
    fasting_blood_sugar, resting_ecg, max_heart_rate, exercise_induced_angina,
    st_depression, st_slope, num_major_vessels, thalassemia
]], columns=X.columns) # Use X.columns from the loaded dataset

# Scale the input data if scaler was successfully fitted
if scaler is not None:
    input_data_scaled = pd.DataFrame(scaler.transform(input_data), columns=input_data.columns)
else:
    input_data_scaled = input_data # Use original data if scaling failed


# Prediction
if st.button('Predict Heart Disease'):
    if loaded_model is not None and scaler is not None:
        # Use scaled data for prediction with Logistic Regression and SVM if you were using those
        # For Random Forest, you can use either scaled or original, but consistency with training is key.
        # In this notebook, RF was trained on original data.
        # If you were to use scaled data for RF, you'd scale input_data using the fitted scaler.
        # Since RF was trained on non-scaled data, we use the original input_data here.
        prediction = loaded_model.predict(input_data)
        prediction_proba = loaded_model.predict_proba(input_data)[:, 1]

        st.subheader('Prediction Result:')
        if prediction[0] == 1:
            st.error(f'Based on the inputs, the model predicts **Heart Disease**.')
        else:
            st.success(f'Based on the inputs, the model predicts **No Heart Disease**.')
    else:
        st.warning("Model or scaler could not be loaded. Please check the file paths and try again.")