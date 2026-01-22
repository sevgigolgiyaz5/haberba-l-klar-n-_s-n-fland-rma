import joblib
import re
import string
from pathlib import Path

import streamlit as st


APP_TITLE = "Haber Başlığı Konu Sınıflandırma"
APP_SUBTITLE = "Naive Bayes + TF‑IDF ile 7 kategori (siyaset, dunya, ekonomi, kultur, saglik, spor, teknoloji)"


def load_stopwords() -> set[str]:
    p = Path(__file__).with_name("turkish_stopwords.txt")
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


@st.cache_resource(show_spinner=False)
def load_artifacts():
    model_path = Path(__file__).with_name("naive_bayes_model.pkl")
    vec_path = Path(__file__).with_name("tfidf_vectorizer.pkl")
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer


CATEGORY_LABELS_TR = {
    "siyaset": "Siyaset",
    "dunya": "Dünya",
    "ekonomi": "Ekonomi",
    "kultur": "Kültür",
    "saglik": "Sağlık",
    "spor": "Spor",
    "teknoloji": "Teknoloji",
}


CATEGORY_COLORS = {
    "siyaset": "#7c3aed",     # violet
    "dunya": "#0ea5e9",       # sky
    "ekonomi": "#f59e0b",     # amber
    "kultur": "#ec4899",      # pink
    "saglik": "#22c55e",      # green
    "spor": "#ef4444",        # red
    "teknoloji": "#14b8a6",   # teal
}


def category_badge(category: str) -> str:
    c = category or ""
    color = CATEGORY_COLORS.get(c, "#334155")
    label = CATEGORY_LABELS_TR.get(c, c)
    return (
        f"<span style='display:inline-block;padding:6px 10px;border-radius:999px;"
        f"background:{color};color:white;font-weight:700;letter-spacing:.2px;'>"
        f"{label}</span>"
    )


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="📰", layout="wide")

    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.6rem; padding-bottom: 2.2rem; }
          .hero {
            padding: 18px 18px;
            border-radius: 18px;
            background: radial-gradient(1200px 300px at 0% 0%, rgba(99,102,241,.25), transparent),
                        radial-gradient(1200px 300px at 100% 0%, rgba(34,197,94,.20), transparent),
                        linear-gradient(135deg, rgba(15,23,42,.90), rgba(2,6,23,.90));
            border: 1px solid rgba(148,163,184,.25);
          }
          .hero h1 { margin: 0 0 6px 0; }
          .hero p { margin: 0; color: rgba(226,232,240,.85); }
          .card {
            padding: 16px 16px;
            border-radius: 16px;
            background: rgba(15,23,42,.55);
            border: 1px solid rgba(148,163,184,.20);
          }
          .muted { color: rgba(226,232,240,.75); }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="hero">
          <h1>{APP_TITLE}</h1>
          <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 1.0], gap="large")

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Başlık Gir")
        st.write('<span class="muted">Bir haber başlığı yazın; model kategoriyi ve olasılık dağılımını gösterecek.</span>', unsafe_allow_html=True)
        title = st.text_area(
            "Haber başlığı",
            placeholder="Örn: Merkez Bankası faiz kararını açıkladı, piyasalar hareketlendi",
            height=120,
            label_visibility="collapsed",
        )
        col_a, col_b, col_c = st.columns([0.6, 0.2, 0.2])
        with col_a:
            predict_btn = st.button("Tahmin Et", type="primary", use_container_width=True)
        with col_b:
            clear_btn = st.button("Temizle", use_container_width=True)
        with col_c:
            demo_btn = st.button("Demo", use_container_width=True)

        if clear_btn:
            st.session_state["title"] = ""

        if demo_btn and not title.strip():
            title = "Mars'ta su izlerine rastlandı: yeni keşif heyecan yarattı"

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card" style="margin-top:14px;">', unsafe_allow_html=True)
        st.subheader("İpuçları")
        st.write(
            "- **Kısa başlıklar** da çalışır ama bağlam arttıkça model daha istikrarlı olur.\n"
            "- Tahminin altındaki **olasılıklar** kararsız vakaları hızlıca görmeyi sağlar.\n"
            "- Model TF‑IDF kullandığı için imla/özel karakter küçük farklar yaratabilir."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Sonuç")
        if not title.strip():
            st.info("Başlık girince burada sonuç gözükecek.")
            st.markdown("</div>", unsafe_allow_html=True)
            return

        if predict_btn or title.strip():
            try:
                model, vectorizer = load_artifacts()
            except Exception as e:
                st.error(f"Model dosyaları yüklenemedi: {e}")
                st.markdown("</div>", unsafe_allow_html=True)
                return

            processed = preprocess_text(title)
            X = vectorizer.transform([processed])
            pred = model.predict(X)[0]

            st.markdown(f"**Tahmin Edilen Kategori:** {category_badge(pred)}", unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[0]
                classes = list(getattr(model, "classes_", []))
                rows = []
                for cls, p in sorted(zip(classes, probs), key=lambda t: t[1], reverse=True):
                    rows.append(
                        {
                            "Kategori": CATEGORY_LABELS_TR.get(cls, str(cls)),
                            "Olasılık": float(p),
                            "_cls": cls,
                        }
                    )

                top_p = max(float(max(probs)), 0.0)
                st.write(f"**Güven (en yüksek olasılık):** {top_p:.2%}")
                st.progress(min(max(top_p, 0.0), 1.0))

                for r in rows:
                    cls = r["_cls"]
                    color = CATEGORY_COLORS.get(cls, "#334155")
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;align-items:center;"
                        f"padding:8px 10px;border-radius:12px;border:1px solid rgba(148,163,184,.18);"
                        f"margin:6px 0;background:rgba(2,6,23,.35)'>"
                        f"<div style='display:flex;gap:10px;align-items:center'>"
                        f"<span style='width:10px;height:10px;border-radius:999px;background:{color};display:inline-block'></span>"
                        f"<span style='font-weight:650'>{r['Kategori']}</span>"
                        f"</div>"
                        f"<span class='muted' style='font-variant-numeric: tabular-nums;'>{r['Olasılık']:.2%}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.warning("Bu model olasılık döndürmüyor (predict_proba yok). Sadece sınıf tahmini gösteriliyor.")

            with st.expander("Ön işleme çıktısı (debug)", expanded=False):
                st.code(processed or "(boş)", language="text")

        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()


