import json
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

lemmatizer = WordNetLemmatizer()

nltk.download('punkt')
nltk.download('wordnet')

# load intents file
with open("intents.json") as file:
    data = json.load(file)

words = []
classes = []
documents = []

# process patterns
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        w = nltk.word_tokenize(pattern)
        words.extend(w)
        documents.append((w, intent["tag"]))
        classes.append(intent["tag"])

words = sorted(set(words))
classes = sorted(set(classes))

training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    pattern_words = doc[0]

    for w in words:
        bag.append(1 if w in pattern_words else 0)

    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1

    training.append([bag, output_row])

training = np.array(training, dtype=object)
train_x = list(training[:,0])
train_y = list(training[:,1])

# build neural network
model = Sequential()
model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(64, activation='relu'))
model.add(Dense(len(train_y[0]), activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

print("Training model...")

model.fit(np.array(train_x), np.array(train_y), epochs=200, batch_size=5)

model.save("chatbot_model.h5")

print("Model created successfully")