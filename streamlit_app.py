import streamlit as st
import requests

# Title
st.title("🎬 Movie Review Sentiment Analyzer")

# Input box
user_input = st.text_area("Enter your movie review:")

# Button
if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        try:
            # Call FastAPI
            response = requests.post(
                "http://api:8000/predict",   # 👈 NOT localhost
                json={"text": user_input}
            )

            result = response.json()

            if "error" in result:
                st.error(result["error"])
            else:
                st.success(f"Prediction: {result['prediction']}")
                st.info(f"Confidence: {result['confidence']}")

                # Optional: show processed text
                if "processed_text" in result:
                    st.write("Processed Text:", result["processed_text"])

        except:
            st.error("API not running. Please start FastAPI server.")