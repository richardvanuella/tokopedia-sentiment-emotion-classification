"""Hierarchy-constrained prediction helpers for sentiment and emotion."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from ml_utils import preprocess


ALLOWED_EMOTIONS = {
    "Positive": ("Happy", "Love"),
    "Negative": ("Anger", "Fear", "Sadness"),
}
LOW_CONFIDENCE_THRESHOLD = 0.60
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "saved_models"
SENTIMENT_MODEL_PATH = MODEL_DIR / "model_sentimen.joblib"
EMOTION_MODEL_PATH = MODEL_DIR / "model_emosi.joblib"


def predict_from_cleaned(cleaned_text, sentiment_model, emotion_model, rating=None):
    if not isinstance(cleaned_text, str) or not cleaned_text.strip():
        raise ValueError("Teks ulasan kosong setelah preprocessing.")

    if rating is not None:
        rating = float(rating)
        if not 1 <= rating <= 5:
            raise ValueError("Rating harus berada pada rentang 1 sampai 5.")

    sentiment_probs = sentiment_model.predict_proba([cleaned_text])[0]
    sentiment_classes = list(sentiment_model.classes_)
    sentiment_index = int(np.argmax(sentiment_probs))
    sentiment = str(sentiment_classes[sentiment_index])
    sentiment_confidence = float(sentiment_probs[sentiment_index])

    if sentiment not in ALLOWED_EMOTIONS:
        raise ValueError(f"Label sentimen tidak dikenal: {sentiment}")

    emotion_probs = emotion_model.predict_proba([cleaned_text])[0]
    emotion_classes = list(emotion_model.classes_)
    allowed_indices = [
        i for i, label in enumerate(emotion_classes)
        if label in ALLOWED_EMOTIONS[sentiment]
    ]
    if not allowed_indices:
        raise ValueError(f"Model emosi tidak memiliki kelas untuk {sentiment}.")

    allowed_probs = emotion_probs[allowed_indices]
    probability_sum = float(allowed_probs.sum())
    conditional_probs = (
        allowed_probs / probability_sum
        if probability_sum > 0
        else np.full(len(allowed_indices), 1 / len(allowed_indices))
    )
    emotion_index = int(np.argmax(conditional_probs))
    emotion = str(emotion_classes[allowed_indices[emotion_index]])
    emotion_confidence = float(conditional_probs[emotion_index])

    confidence = min(sentiment_confidence, emotion_confidence)
    rating_sentiment = None
    if rating is not None:
        rating_sentiment = "Negative" if rating <= 2 else "Positive" if rating >= 4 else None
    rating_conflict = rating_sentiment is not None and rating_sentiment != sentiment
    review_reasons = []
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        review_reasons.append("confidence_below_0.60")
    if rating_conflict:
        review_reasons.append("rating_conflicts_with_sentiment")

    return {
        "sentiment": sentiment,
        "emotion": emotion,
        "confidence_sentiment": sentiment_confidence,
        "confidence_emotion": emotion_confidence,
        "confidence": confidence,
        "status": "Ambigu / Perlu Review" if review_reasons else "OK",
        "review_reasons": review_reasons,
        "rating": rating,
        "rating_conflict": rating_conflict,
        "preprocessed_text": cleaned_text,
    }


def predict_with_models(text, sentiment_model, emotion_model, rating=None):
    if text is None or not str(text).strip():
        raise ValueError("Masukkan teks ulasan terlebih dahulu.")
    cleaned_text = preprocess(str(text))
    return predict_from_cleaned(
        cleaned_text, sentiment_model, emotion_model, rating=rating
    )


@lru_cache(maxsize=1)
def _load_models():
    missing = [
        str(path) for path in (SENTIMENT_MODEL_PATH, EMOTION_MODEL_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("File model tidak ditemukan: " + ", ".join(missing))
    return joblib.load(SENTIMENT_MODEL_PATH), joblib.load(EMOTION_MODEL_PATH)


def predict_review(text, rating=None):
    sentiment_model, emotion_model = _load_models()
    return predict_with_models(text, sentiment_model, emotion_model, rating=rating)
