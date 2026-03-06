import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Clasificador ODS",
    page_icon="🌍",
    layout="centered"
)

ODS_NOMBRES = {
    1: "Fin de la pobreza",
    2: "Hambre cero",
    3: "Salud y bienestar",
    4: "Educación de calidad",
    5: "Igualdad de género",
    6: "Agua limpia y saneamiento",
    7: "Energía asequible y no contaminante",
    8: "Trabajo decente y crecimiento económico",
    9: "Industria, innovación e infraestructura",
    10: "Reducción de las desigualdades",
    11: "Ciudades y comunidades sostenibles",
    12: "Producción y consumo responsables",
    13: "Acción por el clima",
    14: "Vida submarina",
    15: "Vida de ecosistemas terrestres",
    16: "Paz, justicia e instituciones sólidas",
    17: "Alianzas para lograr los objetivos",
}

MODEL_CANDIDATES = [
    "modelo_ods.pkl",
    os.path.join("resources", "models", "modelo_ods.pkl"),
]

@st.cache_resource
def load_model():
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            return joblib.load(path), path
    raise FileNotFoundError(
        "No se encontró 'modelo_ods.pkl'. Asegúrate de subir el archivo del modelo al repositorio."
    )

def format_ods_label(ods_id: int) -> str:
    return f"ODS {ods_id}: {ODS_NOMBRES.get(int(ods_id), 'ODS no identificado')}"

st.title("🌍 Clasificador de textos por ODS")
st.markdown(
    """
    Esta aplicación clasifica un texto libre en el **Objetivo de Desarrollo Sostenible (ODS)** más probable,
    utilizando el **mismo pipeline del microproyecto**: **TF-IDF + reducción dimensional con TruncatedSVD + Regresión Logística**.
    """
)

with st.expander("¿Qué hace esta app?"):
    st.write(
        "Recibe un texto en español, lo transforma con el pipeline entrenado en el notebook y devuelve la predicción del ODS correspondiente."
    )

try:
    model, model_path = load_model()
    st.success(f"Modelo cargado correctamente desde: `{model_path}`")
except Exception as e:
    st.error(str(e))
    st.stop()

texto = st.text_area(
    "Ingresa un texto para clasificar:",
    height=220,
    placeholder=(
        "Ejemplo: Se implementarán programas comunitarios para mejorar el acceso a servicios "
        "de salud materna, prevención de enfermedades y bienestar integral en zonas rurales."
    ),
)

col1, col2 = st.columns(2)
with col1:
    predecir = st.button("Predecir ODS", use_container_width=True)
with col2:
    limpiar = st.button("Limpiar", use_container_width=True)

if limpiar:
    st.rerun()

if predecir:
    if not texto.strip():
        st.warning("Por favor, ingresa un texto antes de predecir.")
    else:
        pred = model.predict([texto])[0]
        st.subheader("Resultado")
        st.metric("Predicción principal", format_ods_label(int(pred)))

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([texto])[0]
            classes = model.classes_
            ranking = (
                pd.DataFrame({"ODS": classes, "Probabilidad": proba})
                .sort_values("Probabilidad", ascending=False)
                .head(3)
                .copy()
            )
            ranking["Descripción"] = ranking["ODS"].apply(lambda x: format_ods_label(int(x)))
            ranking["Probabilidad (%)"] = (ranking["Probabilidad"] * 100).round(2)

            st.subheader("Top 3 ODS más probables")
            for _, row in ranking.iterrows():
                st.write(f"**{row['Descripción']}**")
                st.progress(min(max(float(row["Probabilidad"]), 0.0), 1.0))
                st.caption(f"{row['Probabilidad (%)']} %")

            st.dataframe(
                ranking[["Descripción", "Probabilidad (%)"]].rename(
                    columns={"Descripción": "ODS", "Probabilidad (%)": "Probabilidad (%)"}
                ),
                use_container_width=True,
                hide_index=True,
            )

st.markdown("---")
st.caption("Aplicación desarrollada para el Microproyecto 2 – Clasificación automática de textos según ODS.")
