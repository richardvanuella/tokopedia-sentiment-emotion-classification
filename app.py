from pathlib import Path
import sys

import joblib
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = ROOT_DIR / "training"
MODELS_DIR = ROOT_DIR / "saved_models"
SENTIMENT_MODEL_PATH = MODELS_DIR / "model_sentimen.joblib"
EMOTION_MODEL_PATH = MODELS_DIR / "model_emosi.joblib"

sys.path.insert(0, str(TRAINING_DIR))
from ml_utils import preprocess


st.set_page_config(
    page_title="Analisis Ulasan Tokopedia",
    page_icon="🛍️",
    layout="centered",
)


@st.cache_resource
def load_models():
    return (
        joblib.load(SENTIMENT_MODEL_PATH),
        joblib.load(EMOTION_MODEL_PATH),
    )


def predict(model, text):
    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    confidence = probabilities[list(model.classes_).index(prediction)]
    return str(prediction), float(confidence)


st.title("Analisis Sentimen & Emosi")
st.write(
    "Masukkan ulasan produk dalam Bahasa Indonesia untuk melihat prediksi "
    "sentimen dan emosi."
)

with st.form("review_form"):
    review = st.text_area(
        "Teks ulasan",
        placeholder="Contoh: Barang bagus banget, pengiriman cepat dan penjual ramah.",
        height=140,
    )
    submitted = st.form_submit_button(
        "Analisis ulasan",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not review.strip():
        st.warning("Masukkan teks ulasan terlebih dahulu.")
        st.stop()

    if not SENTIMENT_MODEL_PATH.is_file() or not EMOTION_MODEL_PATH.is_file():
        st.error(
            "File model tidak ditemukan. Pastikan model_sentimen.joblib dan "
            "model_emosi.joblib tersedia di folder saved_models."
        )
        st.stop()

    cleaned_review = preprocess(review)
    if not cleaned_review:
        st.warning("Teks ulasan tidak memiliki kata yang dapat dianalisis.")
        st.stop()

    sentiment_model, emotion_model = load_models()
    sentiment, sentiment_confidence = predict(sentiment_model, cleaned_review)
    emotion, emotion_confidence = predict(emotion_model, cleaned_review)

    st.subheader("Hasil prediksi")
    sentiment_column, emotion_column = st.columns(2)

    with sentiment_column:
        with st.container(border=True):
            st.metric("Sentimen", sentiment)
            st.progress(sentiment_confidence)
            st.caption(f"Keyakinan model: {sentiment_confidence:.1%}")

    with emotion_column:
        with st.container(border=True):
            st.metric("Emosi", emotion)
            st.progress(emotion_confidence)
            st.caption(f"Keyakinan model: {emotion_confidence:.1%}")

    with st.expander("Lihat teks setelah preprocessing"):
        st.write(cleaned_review)
