
import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Display first 5 rows
print(data.head())

# Display column names
print("\nColumn Names:")
print(data.columns)

# Display dataset information
print("\nDataset Information:")
print(data.info())
