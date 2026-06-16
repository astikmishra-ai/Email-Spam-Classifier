import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("spam.csv")

# Convert text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data["message"])

y = data["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# User input
message = input("Enter a message: ")

message_vector = vectorizer.transform([message])

prediction = model.predict(message_vector)

print("Prediction:", prediction[0])