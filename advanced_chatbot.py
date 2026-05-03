import pandas as pd
import numpy as np

# Step 1: Data
data = {
    "text": [
        "hello", "hi", "hey there",
        "what is your name", "who are you",
        "bye", "goodbye",
        "help me", "what can you do",
        "tell me a joke", "make me laugh"
    ],
    "intent": [
        "greeting", "greeting", "greeting",
        "name", "name",
        "goodbye", "goodbye",
        "help", "help",
        "joke", "joke"
    ]
}

df = pd.DataFrame(data)

# Step 2: Preprocessing (important upgrade)
df["text"] = df["text"].str.lower()

# Step 3: TF-IDF (advanced settings)
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1,2)  # unigrams + bigrams
)

X = vectorizer.fit_transform(df["text"])
y = df["intent"]

# Step 4: Model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X, y)

# Step 5: Responses
responses = {
    "greeting": ["Hi!", "Hello!", "Hey there!"],
    "name": ["I am your AI assistant."],
    "goodbye": ["Goodbye!", "See you later!"],
    "help": ["I can chat and answer simple questions."],
    "joke": ["Why did the programmer quit? Too many bugs 😂"]
}

# Step 6: Chat Loop
print("Bot: Hello! Type 'exit' to stop.\n")

while True:
    user_input = input("You: ").lower()

    if user_input == "exit":
        print("Bot: Goodbye!")
        break

    user_vec = vectorizer.transform([user_input])

    # Predict intent + confidence
    probs = model.predict_proba(user_vec)
    confidence = np.max(probs)
    intent = model.classes_[np.argmax(probs)]

    # Confidence check (important)
    if confidence < 0.4:
        print("Bot: I'm not sure I understand. Can you rephrase?")
    else:
        response = np.random.choice(responses[intent])
        print("Bot:", response)