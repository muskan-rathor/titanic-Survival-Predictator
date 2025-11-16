import streamlit as st
import numpy as np
import pickle

# Load the trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🚢 Titanic Survival Prediction App")
st.write("Enter details below to predict whether a passenger survived.")

pclass = st.selectbox("Passenger Class (1 = First, 2 = Second, 3 = Third)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 1, 90, 25)
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
fare = st.slider("Ticket Fare", 0, 500, 32)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])
who = st.selectbox("Who", ["man", "woman", "child"])
adult_male = st.selectbox("Adult Male", [True, False])
class_col = st.selectbox("Class (text)", ["First", "Second", "Third"])

# Convert to model format
sex_val = 1 if sex == "female" else 0
adult_val = True if adult_male else False

input_data = {
    "pclass": pclass,
    "sex": sex,
    "age": age,
    "sibsp": sibsp,
    "parch": parch,
    "fare": fare,
    "embarked": embarked,
    "class": class_col,
    "who": who,
    "adult_male": adult_val
}

import pandas as pd
df = pd.DataFrame([input_data])

if st.button("Predict"):
    pred = model.predict(df)[0]
    if pred == 1:
        st.success("🎉 The passenger survived!")
    else:
        st.error("💀 The passenger did not survive.")
