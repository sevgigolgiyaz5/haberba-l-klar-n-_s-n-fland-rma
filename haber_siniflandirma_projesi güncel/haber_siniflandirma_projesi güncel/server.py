import re
import string
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).parent


def load_stopwords() -> set[str]:
    p = ROOT / "turkish_stopwords.txt"
    if not p.exists():
        return set()
    return set(p.read_text(encoding="utf-8").splitlines())


TURKISH_STOPWORDS = load_stopwords()


def preprocess_text(text: str) -> str:
    text = (text or "").lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    words = [w for w in words if w not in TURKISH_STOPWORDS]
    return " ".join(words)


def load_artifacts():
    # Bu proje artifacts'leri (özellikle TF-IDF vectorizer),
    # eğitim script'i çalışırken __main__.preprocess_text referansı ile pickle'lanmış olabilir.
    # Uvicorn ile çalışınca __main__ modülü uvicorn.__main__ olur ve unpickle hata verir.
    # Bu yüzden unpickle öncesi preprocess_text'i __main__ içine enjekte ediyoruz.
    import __main__  # noqa: WPS433 (runtime import is intentional)

    setattr(__main__, "preprocess_text", preprocess_text)

    model_path = ROOT / "naive_bayes_model.pkl"
    vec_path = ROOT / "tfidf_vectorizer.pkl"
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer


MODEL, VECTORIZER = load_artifacts()


app = FastAPI(title="Haber Sınıflandırma API", version="1.0.0")

# static/ altındaki dosyaları servis et
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")


@app.get("/")
def index():
    return FileResponse(str(ROOT / "index.html"))


@app.post("/predict")
def predict(payload: dict[str, Any]):
    title = str(payload.get("title", "")).strip()
    if not title:
        return {"error": "title boş olamaz"}

    processed = preprocess_text(title)
    X = VECTORIZER.transform([processed])
    pred = MODEL.predict(X)[0]

    result: dict[str, Any] = {
        "title": title,
        "processed": processed,
        "prediction": pred,
    }

    if hasattr(MODEL, "predict_proba"):
        probs = MODEL.predict_proba(X)[0]
        classes = list(getattr(MODEL, "classes_", []))
        result["probabilities"] = [
            {"label": str(c), "prob": float(p)} for c, p in sorted(zip(classes, probs), key=lambda t: t[1], reverse=True)
        ]

    return result


