import streamlit as st
from streamlit_drawable_canvas import st_canvas
from preprocess import process_canvas_image
from model import NeuralNetwork
import os
import numpy as np

st.set_page_config(page_title="Projet IA", layout="wide")
st.title("🧠 Reconnaissance de Chiffres Manuscrits")

if os.path.exists('model_weights.npz'):
    nn = NeuralNetwork()
else:
    st.error("Lancez 'py train.py' d'abord (Téléchargement MNIST).")
    st.stop()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Dessinez :")
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",
        stroke_width=15,               # Trait un peu plus fin pour MNIST
        stroke_color="#000000",        # Noir
        background_color="#FFFFFF",    # Blanc
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )
    predict_btn = st.button("PRÉDIRE")

with col2:
    st.subheader("Résultat IA :")
    
    if canvas_result.image_data is not None:
        img_data = canvas_result.image_data
        X_input, img_debug = process_canvas_image(img_data)
        
        # Vérification si vide
        if np.max(X_input) == 0:
            st.warning("Dessinez un chiffre !")
        else:
            if predict_btn:
                prediction, probability = nn.predict(X_input)
                st.success(f"### Chiffre : **{prediction}**")
                st.info(f"Probabilité : {probability*100:.2f}%")
                
                st.write("Vision de l'IA (28x28 pixels) :")
                st.image(img_debug, width=150, clamp=True)