import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1️⃣ Load Data
data = pd.read_csv("dataset.csv")

# 2️⃣ Split features (X) and labels (y)
X = data['Email_Text']
y = data['Label']

# 3️⃣ Convert text into numerical form
cv = CountVectorizer()
X = cv.fit_transform(X)

# 4️⃣ Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5️⃣ Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# 6️⃣ Make predictions
predictions = model.predict(X_test)

# 7️⃣ Show accuracy
print("Accuracy:", accuracy_score(y_test, predictions))

sample = ["Claim your free prize now!"]
sample_data = cv.transform(sample)
print(model.predict(sample_data))

# 🔹 Interactive testing
while True:
    user_input = input("\nEnter an email (or type 'exit' to quit): ")
    if user_input.lower() == 'exit':
        print("Exiting program...")
        break
    # Convert input to same numerical form
    user_data = cv.transform([user_input])
    prediction = model.predict(user_data)
    print("Prediction:", prediction[0])


