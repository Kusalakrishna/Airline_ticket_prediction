import streamlit as st
import pandas as pd
import pickle
import numpy as np

st.set_page_config(page_title="Flight Price Predictor", layout="wide", initial_sidebar_state="expanded")

@st.cache_resource
def load_model(model_path):
    try:
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def load_data(data_path):
    try:
        df = pd.read_csv(data_path)
        if 'Unnamed: 0' in df.columns:
            df.drop('Unnamed: 0', axis=1, inplace=True)
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

MODEL_PATH = 'flight_price_decision_tree_model.pkl'
DATA_PATH = 'price_prediction.csv'

model = load_model(MODEL_PATH)
df = load_data(DATA_PATH)

if model is None or df is None:
    st.stop()

# --- UI ---
st.title("✈️ Airline Ticket Price Predictor")
st.markdown("Enter your flight details below to get an estimated ticket price.")

st.sidebar.header("Enter Flight Details")

source = st.sidebar.selectbox('Source City', sorted(df['source_city'].unique()))
destination = st.sidebar.selectbox('Destination City', sorted(df['destination_city'].unique()))
dep_time = st.sidebar.selectbox('Departure Time', sorted(df['departure_time'].unique()))
arr_time = st.sidebar.selectbox('Arrival Time', sorted(df['arrival_time'].unique()))
airline = st.sidebar.selectbox('Airline', sorted(df['airline'].unique()))
flight_class = st.sidebar.selectbox('Class', sorted(df['class'].unique()))
stops = st.sidebar.selectbox('Number of Stops', [0, 1, 2])

# Restrict duration to dataset min & max
duration_min, duration_max = float(df['duration'].min()), float(df['duration'].max())
duration = st.sidebar.slider('Duration (in hours)', min_value=duration_min, max_value=duration_max, value=2.5, step=0.5)

# Restrict days_left 0–30
days_left = st.sidebar.slider('Days Left for Departure', min_value=0, max_value=30, value=15)

# --- Prediction Logic ---
if st.button('Predict Price', type="primary"):
    if source == destination:
        st.error("Source and Destination cities cannot be the same.")
    else:
        input_data = pd.DataFrame({
            'airline': [airline],
            'flight': [df['flight'].iloc[0]],
            'source_city': [source],
            'departure_time': [dep_time],
            'stops': [stops],
            'arrival_time': [arr_time],
            'destination_city': [destination],
            'class': [flight_class],
            'duration': [duration],
            'days_left': [days_left]
        })

        # Prepare training template
        X_template = df.drop('price', axis=1)

        # Ensure stops column matches numeric format
        if X_template['stops'].dtype == object:
            X_template['stops'] = X_template['stops'].map({'zero': 0, 'one': 1, 'two_or_more': 2})

        # Combine input with template
        combined = pd.concat([X_template, input_data], ignore_index=True)

        # One-hot encode
        combined_encoded = pd.get_dummies(combined, drop_first=True, dtype=int)

        # Reindex user input to match model features
        user_input_encoded = combined_encoded.tail(1).reindex(columns=combined_encoded.columns, fill_value=0)

        try:
            prediction = model.predict(user_input_encoded)
            predicted_price = round(prediction[0])
            st.success(f"## Predicted Flight Price:  ₹{predicted_price:,}")

            with st.expander("See Your Selections"):
                display_data = input_data.drop('flight', axis=1).T
                display_data.columns = ['Your Input']
                st.table(display_data)
        except Exception as e:
            st.error(f"Prediction error: {e}")
