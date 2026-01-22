import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
import nltk
from nltk.corpus import stopwords
import string

# NLTK'dan Türkçe stop words'ü indirmeye çalışalım, yoksa kendi listemizi kullanırız.
try:
    nltk.download('stopwords', quiet=True)
    turkish_stopwords = set(stopwords.words('turkish'))
except LookupError:
    # Eğer NLTK'da Türkçe stop words yoksa, manuel olarak eklediğimiz dosyayı okuyalım.
    with open('/home/ubuntu/turkish_stopwords.txt', 'r', encoding='utf-8') as f:
        turkish_stopwords = set(f.read().splitlines())

# 1. Veri Yükleme ve Temizleme Fonksiyonu
def load_and_clean_data(file_path):
    """Veri setini yükler, temizler ve DataFrame olarak döndürür."""
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split('\t', 1)
            
            if len(parts) == 2:
                text_with_category = parts[1]
                category_text_parts = text_with_category.split(' , ', 1)
                
                if len(category_text_parts) == 2:
                    category = category_text_parts[0].strip()
                    text = category_text_parts[1].strip()
                    data.append({'Category': category, 'Text': text})
            elif len(parts) == 1 and parts[0]:
                # Başlık satırını veya hatalı satırları atlamak için
                if "category,text" in parts[0].lower():
                    continue
                
                text_with_category = parts[0]
                category_text_parts = text_with_category.split(' , ', 1)
                
                if len(category_text_parts) == 2:
                    category = category_text_parts[0].strip()
                    text = category_text_parts[1].strip()
                    data.append({'Category': category, 'Text': text})

        df = pd.DataFrame(data)
        
        # Kategori ve metin sütunlarında boş değer olup olmadığını kontrol et
        df.dropna(subset=['Category', 'Text'], inplace=True)
        
        # Kategori dağılımını kontrol etmek için
        print("Yüklenen Veri Seti Kategori Dağılımı:")
        print(df['Category'].value_counts())
        
        return df
    except Exception as e:
        print(f"Dosya yükleme veya temizleme hatası: {e}")
        return pd.DataFrame()

# 2. Metin Ön İşleme Fonksiyonu
def preprocess_text(text):
    """Metin temizleme ve ön işleme adımlarını uygular."""
    # Küçük harfe çevirme
    text = text.lower()
    
    # Noktalama işaretlerini kaldırma
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Sayıları kaldırma (isteğe bağlı, haber başlıklarında sayıların anlamı olabilir, ama genel bir temizlik için kaldırıyorum)
    text = re.sub(r'\d+', '', text)
    
    # Birden fazla boşluğu tek boşluğa çevirme
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Stop words kaldırma
    words = text.split()
    words = [word for word in words if word not in turkish_stopwords]
    
    return ' '.join(words)

# 3. Model Eğitimi ve Değerlendirme Fonksiyonu
def train_and_evaluate_model(df):
    """Modeli eğitir, değerlendirir ve sonuçları yazdırır."""
    
    # Özellik ve hedef değişkenleri ayırma
    X = df['Text']
    y = df['Category']
    
    # Veri setini eğitim ve test setlerine ayırma
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Özellik Çıkarımı: TF-IDF Vektörleştirme
    # max_features'ı sınırlayarak modelin daha hızlı eğitilmesini sağlayabiliriz.
    tfidf_vectorizer = TfidfVectorizer(preprocessor=preprocess_text, max_features=5000)
    
    # Eğitim verisi üzerinde fit etme ve transform etme
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    
    # Test verisi üzerinde sadece transform etme
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    
    # Model Eğitimi: Multinomial Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    
    # Tahmin yapma
    y_pred = nb_model.predict(X_test_tfidf)
    
    # Model Değerlendirme
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    
    print("\n--- Model Değerlendirme Sonuçları ---")
    print(f"Doğruluk Oranı (Accuracy): {accuracy:.4f}")
    print("\nSınıflandırma Raporu (Classification Report):")
    print(report)
    
    return accuracy, report, nb_model, tfidf_vectorizer

# Ana Çalışma Bloğu
if __name__ == "__main__":
    file_path = '/home/ubuntu/upload/pasted_file_L2FrKb_7allV03.csv'
    
    # 1. Veri Yükleme ve Temizleme
    df = load_and_clean_data(file_path)
    
    if not df.empty:
        # 2. Model Eğitimi ve Değerlendirme
        accuracy, report, model, vectorizer = train_and_evaluate_model(df)
        
        # Model ve vektörleştiriciyi kaydetme (Zip dosyası için gerekli)
        joblib.dump(model, 'naive_bayes_model.pkl')
        joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
        
        print("\nModel ve Vektörleştirici 'naive_bayes_model.pkl' ve 'tfidf_vectorizer.pkl' olarak kaydedildi.")
        
        # Sonuçları bir dosyaya kaydetme
        with open('model_results.txt', 'w', encoding='utf-8') as f:
            f.write("Haber Başlıkları Konu Sınıflandırma Projesi Sonuçları\n")
            f.write("===================================================\n\n")
            f.write(f"Kullanılan Model: Multinomial Naive Bayes\n")
            f.write(f"Doğruluk Oranı (Accuracy): {accuracy:.4f}\n\n")
            f.write("Sınıflandırma Raporu:\n")
            f.write(report)
            
        print("Model sonuçları 'model_results.txt' dosyasına kaydedildi.")
        
        # Kullanım örneği (predict.py) dosyasını oluşturma
        with open('predict.py', 'w', encoding='utf-8') as f:
            f.write("""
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
    text = re.sub(r'\\d+', '', text)
    
    # Birden fazla boşluğu tek boşluğa çevirme
    text = re.sub(r'\\s+', ' ', text).strip()
    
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

print("\\n--- Örnek Tahminler ---")
for title in test_titles:
    category = predict_category(title)
    print(f"Başlık: '{title}' -> Tahmin Edilen Kategori: {category}")

# Proje hakkında bilgi
print("\\nBu proje, haber başlıklarını Naive Bayes modeli kullanarak sınıflandırmaktadır.")
print("Modelin eğitiminde kullanılan veri seti, ön işleme adımları ve model performansı 'classification_project.py' ve 'model_results.txt' dosyalarında detaylı olarak bulunmaktadır.")
""")
        print("- predict.py (Kullanım örneği) dosyası oluşturuldu.")
        
    else:
        print("Veri setinde kritik bir hata oluştuğu için model eğitimi yapılamadı.")
