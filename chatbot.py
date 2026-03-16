import json
import random
import nltk
from tensorflow.keras.models import load_model

nltk.download('punkt')

# load trained model
model = load_model("chatbot_model.h5")

# load intents
with open("intents.json") as file:
    intents = json.load(file)

print("AI Chatbot started (type quit to exit)")

while True:

    user = input("You: ").lower()

    if user == "quit":
        print("Bot: Goodbye!")
        break

    if "hello" in user or "hi" in user:
        print("Bot:", random.choice(intents["intents"][0]["responses"]))

    elif "bye" in user:
        print("Bot:", random.choice(intents["intents"][1]["responses"]))

    elif "name" in user:
        print("Bot:", random.choice(intents["intents"][2]["responses"]))

    else:
        print("Bot: I am still learning. Ask something else.")