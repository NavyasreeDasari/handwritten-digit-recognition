

import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas


st.set_page_config(
    page_title="Digit Recognizer",
    page_icon="✍️",
    layout="centered"
)

# ------------------------------
# Apple Minimal CSS
# ------------------------------

st.markdown("""
<style>

/* Background */
body {
    background-color: #f5f5f7;
}

/* Main white container */
.main {
    background-color: white;
    padding: 3rem;
    border-radius: 20px;
}

/* Title */
h1 {
    font-weight: 600;
    font-size: 40px;
    text-align: center;
    color: #1d1d1f;
}

/* Subtitle */
p {
    text-align: center;
    color: #6e6e73;
    font-size: 16px;
}

/* Buttons */
.stButton>button {
    background-color: #f2f2f2;
    color: #1d1d1f;
    border-radius: 12px;
    border: none;
    height: 2.8em;
    width: 100%;
    font-weight: 500;
}

.stButton>button:hover {
    background-color: #e5e5e7;
}

</style>
""", unsafe_allow_html=True)


# Load Model


model = load_model("models/mnist_cnn.h5")


# Header


st.markdown("<h1>Handwritten Digit Recognition</h1>", unsafe_allow_html=True)
st.markdown("<p>Draw a digit between 0–9</p>", unsafe_allow_html=True)

st.write("")
st.write("")


#canvas

left_spacer, canvas_col, right_spacer = st.columns([1,2,1])

with canvas_col:
    canvas_result = st_canvas(
        fill_color="black",
        stroke_width=16,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

st.write("")
st.write("")


sp1, button_center, sp2 = st.columns([1,2,1])

with button_center:
    colA, colB = st.columns(2)
    predict_clicked = colA.button("Predict")
    clear_clicked = colB.button("Clear")

if clear_clicked:
    st.experimental_rerun()

#prediction

if predict_clicked and canvas_result.image_data is not None:

    img = canvas_result.image_data.astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (28, 28))
    img = img / 255.0
    img = img.reshape(1, 28, 28, 1)

    prediction = model.predict(img)
    predicted_digit = np.argmax(prediction)

    st.write("")
    st.write("")
    st.markdown(
        f"<h2 style='text-align:center; color:#1d1d1f;'>Prediction: {predicted_digit}</h2>",
        unsafe_allow_html=True
    )

    st.write("")
    st.bar_chart(prediction[0])