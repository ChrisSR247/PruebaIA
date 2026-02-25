import pickle
from datetime import datetime, date

import numpy as np
import pandas as pd
import streamlit as st
from deepface import DeepFace
from PIL import Image
import tempfile
import os

st.set_page_config(page_title="Asistencia con DeepFace", layout="wide")
st.title("Asistencia (DeepFace + SVM)")

PKL_PATH = "face_svm.pkl"

# --------- Cargar modelo SVM ----------
@st.cache_resource
def load_clf():
    if not os.path.exists(PKL_PATH):
        return None
    with open(PKL_PATH, "rb") as f:
        return pickle.load(f)

clf = load_clf()
if clf is None:
    st.error(f"No encuentro {PKL_PATH}. Primero entrena con: python train_faces.py")
    st.stop()

# --------- Estado de asistencia ----------
if "attendance" not in st.session_state:
    st.session_state.attendance = []  # lista de dicts
if "present_today" not in st.session_state:
    st.session_state.present_today = set()  # (fecha, nombre)

with st.sidebar:
    st.header("Parámetros")
    thr = st.slider("Umbral mínimo de confianza", 0.0, 1.0, 0.60, 0.01)
    st.caption("Si la confianza es menor, se marca como Desconocido.")
    st.divider()
    if st.button("🗑️ Borrar asistencia"):
        st.session_state.attendance = []
        st.session_state.present_today = set()
        st.success("Asistencia borrada.")

uploaded = st.file_uploader("Sube una imagen (jpg/png)", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("Sube una imagen para reconocer.")
    st.stop()

pil_img = Image.open(uploaded).convert("RGB")
st.image(pil_img, use_container_width=True)

# Guardar temporalmente porque DeepFace trabaja cómodo con path
with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
    pil_img.save(tmp.name)
    img_path = tmp.name

# --------- Representación (embedding) ----------
# OJO: esto asume una cara principal. Si hay varias personas en una foto,
# DeepFace puede detectar múltiples, pero lo dejamos simple para asistencia básica.
rep = DeepFace.represent(
    img_path=img_path,
    model_name="Facenet512",
    enforce_detection=False
)[0]["embedding"]

os.remove(img_path)

# --------- Predicción ----------
probs = clf.predict_proba([rep])[0]
idx = int(np.argmax(probs))
name = clf.classes_[idx]
conf = float(probs[idx])

if conf < thr:
    pred_label = f"Desconocido ({conf:.2f})"
    recognized_name = None
else:
    pred_label = f"{name} ({conf:.2f})"
    recognized_name = name

st.subheader("Resultado")
st.write(pred_label)

# --------- Registrar asistencia ----------
if st.button("✅ Registrar asistencia", use_container_width=True):
    today = date.today().isoformat()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if recognized_name is None:
        st.error("No se registró: la persona quedó como Desconocido (baja confianza).")
    else:
        key = (today, recognized_name)
        if key in st.session_state.present_today:
            st.warning(f"{recognized_name} ya fue registrado hoy ({today}).")
        else:
            st.session_state.present_today.add(key)
            st.session_state.attendance.append({
                "fecha": today,
                "hora": now,
                "nombre": recognized_name,
                "confianza": round(conf, 3),
            })
            st.success(f"Asistencia registrada: {recognized_name}")

# --------- Historial + CSV ----------
st.subheader("Historial de asistencia")
if st.session_state.attendance:
    df = pd.DataFrame(st.session_state.attendance)
    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar asistencia.csv",
        data=csv,
        file_name="asistencia.csv",
        mime="text/csv",
        use_container_width=True
    )
else:
    st.info("Aún no hay asistencia registrada.")