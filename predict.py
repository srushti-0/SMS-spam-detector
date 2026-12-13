
import joblib

# Load saved model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

print("SMS Spam Detection System")

# Take message from user
message = input("\nEnter your SMS message: ")

# Convert message into numerical format
message = vectorizer.transform([message])

# Predict the result
prediction = model.predict(message)

# Display output
if prediction[0] == "spam":
    print("\nResult: SPAM MESSAGE")
else:
    print("\nResult: NOT SPAM")
