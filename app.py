from pathlib import Path
import sys

import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = ROOT_DIR / "training"
sys.path.insert(0, str(TRAINING_DIR))

from hierarchical_prediction import predict_review


st.set_page_config(
    page_title="Analisis Ulasan Tokopedia",
    page_icon="🛍️",
    layout="centered",
)

st.title("Analisis Sentimen & Emosi")
st.write(
    "Prediksi emosi dibatasi berdasarkan sentimen: Positive → Happy/Love; "
    "Negative → Anger/Fear/Sadness."
)

with st.form("review_form"):
    review = st.text_area(
        "Teks ulasan",
        placeholder="Contoh: Barang bagus banget, pengiriman cepat dan penjual ramah.",
        height=140,
    )
    rating_option = st.selectbox(
        "Customer Rating (opsional)", ["Tidak diberikan", 1, 2, 3, 4, 5]
    )
    submitted = st.form_submit_button(
        "Analisis ulasan", type="primary", use_container_width=True
    )

if submitted:
    rating = None if rating_option == "Tidak diberikan" else int(rating_option)
    try:
        result = predict_review(review, rating=rating)
    except (FileNotFoundError, ValueError) as exc:
        st.warning(str(exc))
        st.stop()

    st.subheader("Hasil prediksi")
    sentiment_column, emotion_column = st.columns(2)
    with sentiment_column:
        with st.container(border=True):
            st.metric("Sentimen", result["sentiment"])
            st.progress(result["confidence_sentiment"])
            st.caption(f"Confidence: {result['confidence_sentiment']:.1%}")
    with emotion_column:
        with st.container(border=True):
            st.metric("Emosi", result["emotion"])
            st.progress(result["confidence_emotion"])
            st.caption(f"Confidence: {result['confidence_emotion']:.1%}")

    st.metric("Confidence keseluruhan", f"{result['confidence']:.1%}")
    if result["status"] == "Ambigu / Perlu Review":
        st.warning(result["status"])
        if result["rating_conflict"]:
            st.caption("Rating tidak selaras dengan sentimen yang diprediksi.")
        if "confidence_below_0.60" in result["review_reasons"]:
            st.caption("Confidence prediksi di bawah 0.60.")
    else:
        st.success("Status: OK")

    with st.expander("Lihat teks setelah preprocessing"):
        st.write(result["preprocessed_text"])
