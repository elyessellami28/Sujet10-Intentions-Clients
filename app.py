import streamlit as st
import joblib
import pandas as pd


# ============================================
# 1. Fonction de nettoyage du texte
# ============================================

def nettoyer_texte(textes):
    s = textes.str.replace(
        r'\{\{[^}]*\}\}',
        ' champ ',
        regex=True
    )
    s = s.str.replace(
        r'\d{5,}',
        ' nombre ',
        regex=True
    )
    return s.str.lower().str.split().str.join(' ')


# ============================================
# 2. Configuration de l'application
# ============================================

st.set_page_config(
    page_title="Classification des messages clients",
    page_icon="💬",
    layout="centered"
)


# ============================================
# 3. Chargement du modèle
# ============================================

@st.cache_resource
def charger_modele():
    return joblib.load("model.joblib")


try:
    modele = charger_modele()
except Exception as e:
    st.error("Erreur lors du chargement du modèle.")
    st.code(str(e))
    st.stop()


# ============================================
# 4. Interface utilisateur
# ============================================

st.title("💬 Classification des messages clients")

st.write(
    "Cette application permet de prédire automatiquement "
    "la catégorie d'un message envoyé au service client."
)

st.info(
    "Entrez un message en anglais pour identifier "
    "automatiquement sa catégorie."
)

message = st.text_area(
    "Votre message client :",
    placeholder="Exemple : I want to track my order...",
    height=150
)


# ============================================
# 5. Prédiction
# ============================================

if st.button("Prédire la catégorie", type="primary"):

    if message.strip():

        message_prepare = pd.Series([message])

        prediction = modele.predict(message_prepare)[0]

        st.success("Prédiction effectuée avec succès !")

        st.subheader("Catégorie prédite :")

        st.markdown(
            f"## 🏷️ {prediction}"
        )

    else:
        st.warning("Veuillez saisir un message avant de lancer la prédiction.")


# ============================================
# 6. Pied de page
# ============================================

st.divider()

st.caption(
    "Projet Machine Learning — Sujet 10 : "
    "Intentions des messages clients"
)