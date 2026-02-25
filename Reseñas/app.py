import time
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

st.set_page_config(page_title="Clasificador de reseñas con embeddings", layout="wide")
st.title("🧠 Clasificador de reseñas/comentarios con embeddings + ML clásico")

# =========================
# Sidebar: configuración
# =========================
st.sidebar.header("Configuración")

dataset_choice = st.sidebar.selectbox(
    "Dataset",
    [
        "amazon_reviews_multi_es (MARC, 1–5 estrellas → 3 clases)",
        "tweet_eval (inglés, sentiment 3 clases)",
    ],
)

embedding_model_name = st.sidebar.text_input(
    "Modelo de embeddings (Sentence-Transformers)",
    value="sentence-transformers/all-MiniLM-L6-v2",
)

clf_choice = st.sidebar.selectbox("Clasificador", ["Logistic Regression", "Linear SVM"])
max_samples = st.sidebar.slider(
    "Máx. ejemplos (para demo rápida)", min_value=2000, max_value=50000, value=12000, step=2000
)

test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random seed", value=42, step=1)

st.sidebar.markdown("---")
run_button = st.sidebar.button("🚀 Entrenar y evaluar")

# =========================
# Carga de datos
# =========================
@st.cache_data(show_spinner=True)
def load_dataset(dataset_choice: str, max_samples: int, random_state: int):
    """
    Devuelve X_text (list[str]) y y (np.array[int]) y label_names (dict[int,str]).
    Requiere: pip install datasets
    """
    from datasets import load_dataset

    if dataset_choice.startswith("amazon_reviews_multi_es"):
        # Variante ligera en HF con español (210k filas).
        # Campos típicos: text, label (0..4) o estrellas/label_text dependiendo del fork.
        ds = load_dataset("SetFit/amazon_reviews_multi_es")

        # Unificamos split: train/test si existe; si no, tomamos 'train' y hacemos split luego.
        if "test" in ds:
            base = ds["train"].shuffle(seed=random_state)
        else:
            base = ds["train"].shuffle(seed=random_state)

        base = base.select(range(min(max_samples, len(base))))

        # Intentamos detectar columnas comunes:
        col_text = "text" if "text" in base.column_names else None
        if col_text is None:
            # fallback: algunas versiones usan "review_body"
            for c in ["review_body", "content", "sentence"]:
                if c in base.column_names:
                    col_text = c
                    break
        if col_text is None:
            raise ValueError(f"No encuentro columna de texto. Columnas: {base.column_names}")

        # Etiqueta: normalmente es estrella 1..5 o label 0..4
        if "label" in base.column_names:
            stars = np.array(base["label"])  # 0..4
            stars = stars + 1  # 1..5
        elif "stars" in base.column_names:
            stars = np.array(base["stars"])
        else:
            raise ValueError(f"No encuentro columna de etiqueta. Columnas: {base.column_names}")

        # Mapear 1-2 = negativo, 3 = neutral, 4-5 = positivo
        y = np.where(stars <= 2, 0, np.where(stars == 3, 1, 2))
        X_text = list(base[col_text])

        label_names = {0: "negativo", 1: "neutral", 2: "positivo"}
        meta = {
            "dataset_id": "SetFit/amazon_reviews_multi_es (derivado de MARC / amazon_reviews_multi)",
            "n_rows_used": len(X_text),
        }
        return X_text, y, label_names, meta

    else:
        # TweetEval (muchas tareas; usamos "sentiment")
        ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        base = ds["train"].shuffle(seed=random_state).select(range(min(max_samples, len(ds["train"]))))

        X_text = list(base["text"])
        # TweetEval sentiment suele estar codificado como 0/1/2 (dependiendo de la versión);
        # para evitar suposiciones raras, tratamos como multiclass directa:
        y = np.array(base["label"]).astype(int)

        # Nombre genérico si no sabemos el mapping exacto en tu versión:
        uniq = sorted(list(set(y.tolist())))
        label_names = {k: f"clase_{k}" for k in uniq}
        meta = {
            "dataset_id": "cardiffnlp/tweet_eval (task=sentiment)",
            "n_rows_used": len(X_text),
        }
        return X_text, y, label_names, meta

# =========================
# Embeddings
# =========================
@st.cache_resource(show_spinner=True)
def load_embedder(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)

def embed_texts(embedder, texts, batch_size=64):
    return np.array(embedder.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True))

# =========================
# Entrenamiento/evaluación
# =========================
def train_and_eval(X_text, y, label_names, clf_choice, test_size, random_state, embedder):
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=test_size, random_state=random_state, stratify=y
    )

    t0 = time.time()
    Xtr = embed_texts(embedder, X_train)
    Xte = embed_texts(embedder, X_test)
    embed_time = time.time() - t0

    if clf_choice == "Logistic Regression":
        clf = LogisticRegression(max_iter=2000, n_jobs=None, class_weight="balanced")
    else:
        clf = LinearSVC(class_weight="balanced")

    t1 = time.time()
    clf.fit(Xtr, y_train)
    train_time = time.time() - t1

    y_pred = clf.predict(Xte)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    report = classification_report(
        y_test, y_pred,
        labels=sorted(label_names.keys()),
        target_names=[label_names[k] for k in sorted(label_names.keys())],
        digits=4,
        zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred, labels=sorted(label_names.keys()))
    return {
        "acc": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "report": report,
        "cm": cm,
        "embed_time": embed_time,
        "train_time": train_time,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

# =========================
# UI
# =========================
st.markdown(
    """
**Pipeline**:
1) Cargar textos etiquetados (dataset público)  
2) Generar **embeddings** con un modelo preentrenado (Sentence-Transformers)  
3) Entrenar clasificador (LR / SVM) sobre embeddings  
4) Evaluar con **Accuracy** y **F1** (por clase + macro/weighted)
"""
)

if run_button:
    with st.spinner("Cargando dataset..."):
        X_text, y, label_names, meta = load_dataset(dataset_choice, max_samples, random_state)

    st.success(f"Dataset cargado: {meta['dataset_id']} | n={meta['n_rows_used']}")
    st.write("Distribución de clases (en el subset usado):")
    dist = pd.Series(y).value_counts().sort_index()
    dist.index = [label_names.get(int(i), str(i)) for i in dist.index]
    st.dataframe(dist.rename("count"))

    with st.spinner("Cargando modelo de embeddings..."):
        embedder = load_embedder(embedding_model_name)

    st.info(f"Embeddings: **{embedding_model_name}** (normalizados)")

    with st.spinner("Entrenando y evaluando..."):
        out = train_and_eval(
            X_text, y, label_names, clf_choice, test_size, random_state, embedder
        )

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{out['acc']:.4f}")
    col2.metric("F1 macro", f"{out['f1_macro']:.4f}")
    col3.metric("F1 weighted", f"{out['f1_weighted']:.4f}")

    st.caption(f"n_train={out['n_train']} | n_test={out['n_test']} | embed_time={out['embed_time']:.1f}s | train_time={out['train_time']:.1f}s")

    st.subheader("Reporte por clase")
    st.code(out["report"], language="text")

    st.subheader("Matriz de confusión")
    cm_df = pd.DataFrame(
        out["cm"],
        index=[f"true_{label_names[k]}" for k in sorted(label_names.keys())],
        columns=[f"pred_{label_names[k]}" for k in sorted(label_names.keys())],
    )
    st.dataframe(cm_df)
else:
    st.warning("Configura parámetros en la barra lateral y pulsa **Entrenar y evaluar**.")