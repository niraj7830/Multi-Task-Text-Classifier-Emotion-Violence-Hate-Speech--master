import streamlit as st
from tensorflow import keras
#from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle  # For loading the tokenizer

# Load the saved model and tokenizer
model = keras.models.load_model('multi_task_lstm.h5')

# Load the tokenizer
with open('tokenizer.pkl', 'rb') as handle:
    tokenizer = pickle.load(handle)

# Preprocessing function
def preprocess_text(input_text, max_length):
    input_sequence = tokenizer.texts_to_sequences([input_text])
    input_padded = pad_sequences(input_sequence, maxlen=max_length, padding='post')
    return input_padded

# Streamlit UI
st.title("Multi-Task Text Classifier (Emotion, Violence, Hate Speech)")

user_input = st.text_area("Enter a sentence for classification:")

if st.button("Classify"):
    if user_input.strip():
        input_padded = preprocess_text(user_input, max_length=50)  # Adjust max_length accordingly
        
        # Prediction
        predictions = model.predict({
            'emotion_input': input_padded,
            'violence_input': input_padded,
            'hate_input': input_padded
        })

        # Determine major category and sub-labels
        major_labels = ['Emotion', 'Violence', 'Hate']
        major_label_index = np.argmax([np.max(predictions[0]), np.max(predictions[1]), np.max(predictions[2])])
        major_label = major_labels[major_label_index]

        emotion_labels_text = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
        violence_labels_text = ['sexual_violence', 'physical_violence', 'emotional_violence', 'harmful_traditional_practice', 'economic violence']
        hate_labels_text = ['offensive speech', 'neither', 'hate speech']

        if major_label == 'Emotion':
            sub_label = emotion_labels_text[np.argmax(predictions[0])]
        elif major_label == 'Violence':
            sub_label = violence_labels_text[np.argmax(predictions[1])]
        else:
            sub_label = hate_labels_text[np.argmax(predictions[2])]

        st.write(f"**Major Category:** {major_label}")
        st.write(f"**Sub-Category:** {sub_label}")
    else:
        st.warning("Please enter some text for classification.")
