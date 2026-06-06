

#This file contains the implementation of the chatbot user interface
#using Streamlit. It is responsible for loading the trained model,
#processing user input, generating predictions, and displaying
#responses through an interactive web-based interface.

#The interface allows users to communicate with the chatbot
#and receive automated answers to customer service inquiries in real time.

import streamlit as st
import numpy as np
import pickle
import nltk


from keras.models import load_model
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

################################33#

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

#########################################


model = load_model(
    "chat_bot.h5",
    compile=False
)

with open("chatbot_vocab.pkl", "rb") as f:
    vocab = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)


#######################################
def clean_text(text):

  tokens = nltk.word_tokenize(text)
  tokens = [lemmatizer.lemmatize(word) for word in tokens]

  stop_words = stopwords.words('english')

  tokens = [word for word in tokens if word not in stop_words]

  return tokens

###############################3

def bag_of_words(text, vocab):

  tokens = clean_text(text)

  bow = [0] * len(vocab)

  for w in tokens:
        for idx, word in enumerate(vocab):
            if word == w:
                bow[idx] = 1

  return np.array(bow)
#############################################



def chatbot_response(text):

    bow = bag_of_words(text, vocab)
    bow = bow.reshape(1, -1)

    prediction = model.predict(bow, verbose=0)

    confidence = np.max(prediction)

    if confidence < 0.5:
        return "Sorry, I don't understand your question."

    class_index = np.argmax(prediction)

    return le.inverse_transform([class_index])[0]

###########################################

st.title("Customer Support Assistant Chatbot")

st.write("n AI-powered assistant that answers customer questions instantly based on trained FAQ data.")

user_input = st.text_input("Ask your question:")

if st.button("Send"):

    if user_input:

        answer = chatbot_response(user_input)

        st.write("Bot:", answer)