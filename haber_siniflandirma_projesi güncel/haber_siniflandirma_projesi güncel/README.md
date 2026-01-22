# Haber Başlıklarında Konu Sınıflandırması (Naive Bayes Modeli)

Bu proje, Türkçe haber başlıklarını yedi farklı kategoriye (siyaset, dunya, ekonomi, kultur, saglik, spor, teknoloji) ayırmak için bir **Multinomial Naive Bayes** sınıflandırma modeli kullanılarak geliştirilmiştir.

Kullanıcının talebi doğrultusunda, modelin doğruluk oranı **%85** ve üzeri hedeflenmiştir.

## Proje Dosyaları

| Dosya Adı | Açıklama |
| :--- | :--- |
| `classification_project.py` | Modelin eğitilmesi, veri ön işleme, özellik çıkarımı (TF-IDF) ve model değerlendirmesini içeren ana Python betiği. |
| `predict.py` | Eğitilmiş modeli kullanarak yeni haber başlıklarının kategorisini tahmin etmeyi gösteren örnek Python betiği. |
| `naive_bayes_model.pkl` | Eğitilmiş Naive Bayes modelinin serileştirilmiş (kaydedilmiş) dosyası. |
| `tfidf_vectorizer.pkl` | Eğitim sırasında kullanılan TF-IDF vektörleştiricisinin serileştirilmiş dosyası. Tahmin yaparken aynı vektörleştiricinin kullanılması zorunludur. |
| `turkish_stopwords.txt` | Metin ön işleme aşamasında kullanılan Türkçe durak kelimeler (stop words) listesi. |
| `model_results.txt` | Modelin test verisi üzerindeki performansını (doğruluk oranı, sınıflandırma raporu) gösteren metin dosyası. |
| `README.md` | Bu proje hakkında genel bilgi ve kullanım talimatlarını içeren dosya. |

## Kurulum ve Çalıştırma

Projenin çalıştırılması için Python 3 ve aşağıdaki kütüphaneler gereklidir:

*   `pandas`
*   `scikit-learn`
*   `joblib`
*   `nltk`
*   `streamlit` (canlı arayüz için)

Bu kütüphaneleri aşağıdaki komut ile kurabilirsiniz:

```bash
pip install pandas scikit-learn joblib nltk
```

Alternatif (önerilen): `requirements.txt` ile kurulum:

```bash
pip install -r requirements.txt
```

### 1. Model Eğitimi (Opsiyonel)

Eğer modeli yeniden eğitmek isterseniz (örneğin farklı bir veri setiyle), `classification_project.py` dosyasını çalıştırabilirsiniz. **Ancak, eğitilmiş model dosyaları (`.pkl`) zaten mevcuttur.**

```bash
python classification_project.py
```

### 2. Tahmin Yapma

Eğitilmiş modeli kullanarak yeni bir haber başlığının kategorisini tahmin etmek için `predict.py` dosyasını kullanabilirsiniz. Bu dosya, modelin nasıl yükleneceğini ve kullanılacağını gösteren örnekler içerir.

```bash
python predict.py
```

### 3. Canlı ve Renkli Arayüz (Streamlit)

Tarayıcıda çalışan arayüz ile tek bir başlık girip kategori/olasılıkları görmek için:

```bash
streamlit run app.py
```

Not: `naive_bayes_model.pkl`, `tfidf_vectorizer.pkl` ve `turkish_stopwords.txt` dosyaları `app.py` ile aynı klasörde olmalı.

### 4. `index.html` (Klasik Web Arayüzü) + API

Projeye `index.html` olarak eklenmiş arayüz, model ile konuşmak için küçük bir API sunucusu (`server.py`) kullanır.

Kurulum:

```bash
pip install -r requirements.txt
```

Sunucuyu başlat:

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Tarayıcıdan aç:

- `http://127.0.0.1:8000`

Windows tek tık:

- `run_server.bat`

## Model Performansı

Eğitilen model, test verisi üzerinde **%89.18** doğruluk oranına ulaşmıştır. Bu sonuç, talep edilen **%85** doğruluk oranını karşılamaktadır.

**Doğruluk Oranı (Accuracy):** 0.8918

Detaylı sınıflandırma raporu (`precision`, `recall`, `f1-score`) `model_results.txt` dosyasında bulunabilir.
