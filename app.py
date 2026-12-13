
import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page title
st.title("SMS Spam Detection")
st.write("Enter a message to check whether it is Spam or Not Spam.")

# Message input
message = st.text_area("Enter your SMS message")

# Prediction button
if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:
        # Convert message into numerical form
        message_vector = vectorizer.transform([message])

        # Predict message category
        prediction = model.predict(message_vector)[0]

        # Get prediction probability
        probabilities = model.predict_proba(message_vector)[0]
        confidence = max(probabilities) * 100

        # Display result
        if prediction == "spam":
            st.error("SPAM MESSAGE")
        else:
            st.success("NOT SPAM")

        st.write(f"Prediction Confidence: {confidence:.2f}%")
