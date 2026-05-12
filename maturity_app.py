import streamlit as st
from PIL import Image
from transformers import pipeline

# Configuration de la page
st.set_page_config(page_title="Détecteur de Maturité", page_icon="🍓")

st.title("🍓 Détecteur de Maturité (Fruits Rouges)")
st.write("Uploadez une image de fruit rouge (comme une fraise) pour savoir s'il est mûr ou non.")

# Chargement du modèle avec mise en cache pour éviter de le recharger à chaque interaction
@st.cache_resource
def load_model():
    # Utilisation d'un modèle "zero-shot" qui permet de classifier sans entraînement préalable spécifique
    return pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")

with st.spinner('Chargement de l\'intelligence artificielle...'):
    classifier = load_model()

# Interface d'upload
uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png", "webp", "bmp", "heic"])

if uploaded_file is not None:
    # Affichage de l'image
    image = Image.open(uploaded_file)
    # Convertir en RGB pour éviter les erreurs avec les images ayant un fond transparent (RGBA)
    image = image.convert("RGB")
    st.image(image, caption='Image chargée', use_container_width=True)
    
    st.write("Analyse en cours...")
    
    # Classification
    candidate_labels = ["fruit rouge mûr", "fruit non mûr vert"]
    results = classifier(image, candidate_labels=candidate_labels)
    
    # Interprétation du meilleur résultat
    best_label = results[0]["label"]
    score = results[0]["score"]
    
    st.markdown("### Résultat :")
    if best_label == "fruit rouge mûr":
        st.success(f"✅ Mûr")
    else:
        st.error(f"❌ Non mûr")
        
    # Optionnel: afficher le détail technique dans un menu déroulant pour garder l'interface simple
    with st.expander("Voir les détails de l'analyse"):
        for res in results:
            st.write(f"- {res['label']} : {res['score']:.1%}")
