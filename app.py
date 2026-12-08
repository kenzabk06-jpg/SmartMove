
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

# =====================================
# 1. Configuration de l'application
# =====================================

st.set_page_config(
    page_title="SmartMove",
    page_icon="🏃",
    layout="wide"
)

st.title("🏃 SmartMove")
st.subheader("Human Activity Recognition")

st.write(
    "SmartMove utilise le Machine Learning pour "
    "reconnaître les activités humaines à partir "
    "des données des capteurs d'un smartphone."
)

# =====================================
# 2. Charger le modèle
# =====================================

MODEL_PATH = Path(__file__).parent / "models" / "smartmove_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model_data = load_model()

    model = model_data["model"]
    feature_names = model_data["feature_names"]
    activity_names = model_data["activity_names"]

    st.success("Modèle SmartMove chargé avec succès !")

except Exception as e:
    st.error(f"Erreur lors du chargement du modèle : {e}")
    st.stop()

# =====================================
# 3. Présenter les activités
# =====================================

st.markdown("### Activités reconnues")

st.write(
    "WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | "
    "SITTING | STANDING | LAYING"
)

# =====================================
# 4. Choisir les données
# =====================================

st.markdown("### Tester SmartMove")

use_sample = st.button("Utiliser une observation prédéfinie")

st.markdown("### Charger les données des capteurs")

no_header = st.checkbox(
    "Mon fichier CSV ne contient pas de noms de colonnes"
)

uploaded_file = st.file_uploader(
    "Choisissez un fichier CSV contenant les 561 caractéristiques",
    type=["csv"]
)

data = None

# =====================================
# 5. Lire les données
# =====================================

try:

    if uploaded_file is not None:

        if no_header:
            data = pd.read_csv(uploaded_file, header=None)

            if data.shape[1] == len(feature_names):
                data.columns = feature_names

        else:
            data = pd.read_csv(uploaded_file)

        st.info("Source : fichier CSV importé")

    elif use_sample:

        sample_path = (
            Path(__file__).parent / "sample_observation.csv"
        )

        if not sample_path.exists():
            st.error(
                "Le fichier d'observation prédéfinie est introuvable."
            )
            st.stop()

        data = pd.read_csv(sample_path, header=None)

        if data.shape[1] == len(feature_names):
            data.columns = feature_names
            st.info("Source : observation prédéfinie")

    # =====================================
    # 6. Vérifier les données
    # =====================================

    if data is not None:

        st.write("Dimensions du fichier :", data.shape)

        if data.shape[1] != len(feature_names):

            st.error(
                f"Le fichier doit contenir exactement "
                f"{len(feature_names)} caractéristiques."
            )

        elif list(data.columns) != list(feature_names):

            st.error(
                "Les noms ou l'ordre des colonnes sont incorrects."
            )

        elif data.isnull().values.any():

            st.error("Le fichier contient des valeurs manquantes.")

        else:

            data = data.apply(pd.to_numeric, errors="raise")

            if not np.isfinite(data.to_numpy()).all():

                st.error("Le fichier contient des valeurs infinies.")

            else:

                # =====================================
                # 7. Effectuer les prédictions
                # =====================================

                predictions = model.predict(data)

                probabilities = model.predict_proba(data)

                results = [
                    activity_names[int(prediction) - 1]
                    for prediction in predictions
                ]

                confidence = probabilities.max(axis=1) * 100

                st.success("Prédictions réalisées avec succès !")

                # =====================================
                # 8. Afficher les résultats
                # =====================================

                result_df = pd.DataFrame({
                    "Activité prédite": results,
                    "Confiance (%)": confidence.round(2)
                })

                st.markdown("### Résultats des prédictions")

                st.dataframe(
                    result_df,
                    use_container_width=True
                )

                # =====================================
                # 9. Graphique de répartition
                # =====================================

                st.markdown("### Répartition des activités")

                counts = result_df[
                    "Activité prédite"
                ].value_counts()

                st.bar_chart(counts)

                # =====================================
                # 10. Visualisation des caractéristiques
                # =====================================

                st.markdown(
                    "### Visualisation des caractéristiques"
                )

                st.write(
                    "Les 10 caractéristiques ayant les plus grandes "
                    "valeurs absolues dans la première observation."
                )

                # Trouver les 10 caractéristiques les plus élevées
                top_features = (
                    data.iloc[0]
                    .abs()
                    .nlargest(10)
                    .index
                )

                # Récupérer les valeurs réelles
                feature_values = data.iloc[0][top_features]

                # Créer le graphique
                feature_chart = pd.DataFrame({
                    "Valeur": feature_values
                })

                st.bar_chart(feature_chart)

                # =====================================
                # 11. Télécharger les résultats
                # =====================================

                st.markdown("### Télécharger les résultats")

                st.download_button(
                    label="Télécharger les résultats",
                    data=result_df.to_csv(index=False),
                    file_name="smartmove_predictions.csv",
                    mime="text/csv"
                )

    elif uploaded_file is None and not use_sample:

        st.info(
            "Importez un fichier CSV ou utilisez une "
            "observation prédéfinie pour commencer."
        )

except Exception as e:

    st.error(f"Une erreur est survenue : {e}")
