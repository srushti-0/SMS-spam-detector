
# SMS Spam Detection using Machine Learning

## Project Overview
This project classifies SMS messages into two categories:
- Spam
- Not Spam (Ham)

It uses Natural Language Processing (NLP) and Machine Learning.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit

## Dataset
SMS Spam Collection Dataset from Kaggle.

The dataset contains 5,572 messages.
After removing duplicates, 5,169 messages were used.

## Model Development
1. Loaded and cleaned the dataset.
2. Removed duplicate messages.
3. Separated messages and labels.
4. Converted text into numerical features using TF-IDF.
5. Split data into 80% training and 20% testing.
6. Trained a Multinomial Naive Bayes classifier.
7. Evaluated the model using accuracy, precision, recall and F1-score.

## Model Performance
- Overall accuracy: Approximately 95%
- Spam precision: 1.00
- Spam recall: 0.62
- Spam F1-score: 0.76

## Project Features
- Predicts whether an SMS is Spam or Not Spam.
- Displays prediction confidence.
- Provides a simple browser interface using Streamlit.

## How to Run

Install dependencies:

pip install -r requirements.txt

Run the application:

python -m streamlit run app.py

## Project Structure

SMS-Spam-Detection/
- dataset/
- train.py
- predict.py
- app.py
- model.pkl
- vectorizer.pkl
- requirements.txt
- README.md
- .gitignore
