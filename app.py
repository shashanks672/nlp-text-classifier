import streamlit as st
from predict import predict_message

st.title("📩 Spam Classifier")

msg = st.text_input("Enter message:")

if st.button("Predict"):
    result = predict_message(msg)
    st.write("Result:", result)