
import joblib
import pandas as pd
import re
import string
import os

# Stop words listesini yükle
try:
    with open('turkish_stopwords.txt', 'r', encoding='utf-8') as f_sw:
        turkish_stopwords = set(f_sw.read().splitlines())
except FileNotFoundError:
    print("HATA: 'turkish_stopwords.txt' dosyası bulunamadı. Lütfen dosyanın aynı dizinde olduğundan emin olun.")
    turkish_stopwords = set()

# Ön işleme fonksiyonu (eğitimde kullanılanla aynı olmalı)
def preprocess_text(text):
    # Küçük harfe çevirme
    text = text.lower()
    
    # Noktalama işaretlerini kaldırma
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Sayıları kaldırma
    text = re.sub(r'\d+', '', text)
    
    # Birden fazla boşluğu tek boşluğa çevirme
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Stop words kaldırma
    words = text.split()
    words = [word for word in words if word not in turkish_stopwords]
    
    return ' '.join(words)

# Model ve vektörleştiriciyi yükle
try:
    model = joblib.load('naive_bayes_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    print("Model ve vektörleştirici başarıyla yüklendi.")
except FileNotFoundError:
    print("HATA: Model veya vektörleştirici dosyaları bulunamadı. Lütfen 'naive_bayes_model.pkl' ve 'tfidf_vectorizer.pkl' dosyalarının aynı dizinde olduğundan emin olun.")
    exit()

# Tahmin yapma fonksiyonu
def predict_category(news_title):
    # Ön işleme
    preprocessed_title = preprocess_text(news_title)
    
    # Vektörleştirme
    title_vectorized = vectorizer.transform([preprocessed_title])
    
    # Tahmin
    prediction = model.predict(title_vectorized)[0]
    
    return prediction

# Örnek Kullanım
test_titles = [
    "Fenerbahçe, deplasmanda Galatasaray'ı 3-0 yendi.", # spor
    "Merkez Bankası faiz kararını açıkladı, dolar düştü.", # ekonomi
    "Yeni çıkan bilim kurgu filmi gişede rekor kırdı.", # kultur
    "Mars'ta su izlerine rastlandı, yeni keşif heyecan yarattı.", # teknoloji veya dunya
    "Başbakan, yeni anayasa paketi hakkında açıklama yaptı." # siyaset
]

print("\n--- Örnek Tahminler ---")
for title in test_titles:
    category = predict_category(title)
    print(f"Başlık: '{title}' -> Tahmin Edilen Kategori: {category}")

# Proje hakkında bilgi
print("\nBu proje, haber başlıklarını Naive Bayes modeli kullanarak sınıflandırmaktadır.")
print("Modelin eğitiminde kullanılan veri seti, ön işleme adımları ve model performansı 'classification_project.py' ve 'model_results.txt' dosyalarında detaylı olarak bulunmaktadır.")
