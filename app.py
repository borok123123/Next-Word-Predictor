import sys

import numpy as np
import pickle
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Map legacy Keras tokenizer paths so the pickled tokenizer loads on newer TF/Keras
try:
    from tensorflow.keras import preprocessing
    sys.modules['keras.src.legacy.preprocessing.text'] = preprocessing.text
    sys.modules['keras.preprocessing.text'] = preprocessing.text
except ImportError:
    pass

MAX_SEQUENCE_LEN = 40


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    """Load the model and tokenizer once per server, not on every click."""
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    model = tf.keras.models.load_model('my_model.h5', compile=False)
    index_to_word = {index: word for word, index in tokenizer.word_index.items()}
    return model, tokenizer, index_to_word


def predict_next_words(model, tokenizer, index_to_word, seed_text, num_words):
    for _ in range(num_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=MAX_SEQUENCE_LEN - 1, padding='pre')
        predicted = int(np.argmax(model.predict(token_list, verbose=0), axis=-1)[0])
        seed_text += " " + index_to_word.get(predicted, "")
    return seed_text.strip()


st.set_page_config(
    page_title="Next Word Prediction",
    page_icon="🔤",
    layout="wide",
)

st.markdown("""
    <style>
        .big-font { font-size:80px; font-weight:1000; }
        .small-font { font-size:40px; font-weight:700; }
    </style>""", unsafe_allow_html=True)

st.markdown('<p class="big-font"><center class="big-font">Next Word Prediction Using LSTM</center></p>', unsafe_allow_html=True)
st.markdown('<p class="big-font"><center class="small-font">Made by :- Kamal Boro</center></p>', unsafe_allow_html=True)
st.markdown("""---""")

st.subheader("Brief Description :")
st.markdown("""
    - Based on **:red[LSTM]** model, which is a type of **:blue[RNN(Recurrent Neural Network)]**.
    - RNN is an architecture of DEEP LEARNING that allows previous outputs to be used as inputs while maintaining hidden states.
    - The dataset used is **:red[Medium Articles]**, which consists of 6508 records trained for 50 epochs.
    - Dataset Link - https://www.kaggle.com/datasets/dorianlazar/medium-articles-dataset
    """)

model, tokenizer, index_to_word = load_artifacts()

st.markdown("<p style='font-size: 25px; text-align: center'>Enter the Sentence you want to Auto complete</p>", unsafe_allow_html=True)
text = st.text_input("Sentence", placeholder="e.g. machine learning is", label_visibility="collapsed")

st.markdown("<br><br>", unsafe_allow_html=True)

st.markdown("<p style='font-size: 25px; text-align: center'>Number of words to be added/completed :-</p>", unsafe_allow_html=True)
level = st.slider("Number of words", 1, 20, 5, label_visibility="collapsed")

if st.button('Submit'):
    if not text.strip():
        st.warning("Please type a sentence first.")
    else:
        with st.spinner("Predicting..."):
            output = predict_next_words(model, tokenizer, index_to_word, text, level)
        st.success(output)
        st.balloons()
