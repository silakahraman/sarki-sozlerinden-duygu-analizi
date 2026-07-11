# 🎵 Şarkı Sözlerinden Duygu Analizi

Bu proje, doğal dil işleme (NLP) ve makine öğrenmesi teknikleri kullanılarak şarkı sözlerinden duygu tahmini gerçekleştirmek amacıyla geliştirilmiştir.

---

# 📌 Proje Amacı

Projede şarkı sözleri analiz edilerek ait oldukları duygu sınıfı tahmin edilmektedir.

Metin verileri TF-IDF yöntemiyle sayısal özelliklere dönüştürülmüş ve Logistic Regression algoritması kullanılarak çok sınıflı bir sınıflandırma modeli oluşturulmuştur.

---

# 🚀 Gerçekleştirilen İşlemler

- Şarkı sözlerinden oluşan veri seti hazırlandı.
- Yaklaşık 3000 şarkı sözü manuel olarak etiketlendi.
- Veri temizleme ve ön işleme işlemleri gerçekleştirildi.
- TF-IDF yöntemi kullanılarak metinler sayısallaştırıldı.
- Logistic Regression modeli eğitildi.
- Eğitilen model `.pkl` formatında kaydedildi.
- Streamlit kullanılarak kullanıcı dostu web arayüzü geliştirildi.

---

# 🤖 Kullanılan Algoritmalar

- TF-IDF Vectorizer
- Logistic Regression

---

# 🛠️ Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Pickle

---

# 📁 Proje Yapısı

```text
emotion-analysis-from-song-lyrics/

├── main.py
├── vectorize.py
├── emotion_model.pkl
├── tfidf_vectorizer.pkl
├── labeled_data.xlsx
├── requirements.txt
└── README.md
```

---

# ⚙️ Kurulum

Gerekli kütüphaneleri yükleyin.

```bash
pip install -r requirements.txt
```

Ardından uygulamayı çalıştırın.

```bash
streamlit run main.py
```

---

# 🎯 Proje Özellikleri

- Çok sınıflı duygu analizi
- Metin ön işleme
- TF-IDF tabanlı özellik çıkarımı
- Makine öğrenmesi modeli
- Streamlit arayüzü

---
