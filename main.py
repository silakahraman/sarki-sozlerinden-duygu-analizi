import streamlit as st
import pickle
import whisper
import os
import re
import pandas as pd
import matplotlib.pyplot as plt

# Sayfa Ayarları
st.set_page_config(page_title="Müzik Duygu Analizi", page_icon="🎵")
st.title("🎵 MP3'ten Duygu Analizi Pro")
st.write("Şarkını yükle, modelin iç dünyasını keşfet!")

# 1. Model ve Vectorizer'ı Yükle
@st.cache_resource
def load_models():
    model = pickle.load(open('emotion_model.pkl', 'rb'))
    vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))
    whisper_model = whisper.load_model("large-v3") 
    return model, vectorizer, whisper_model

model, vectorizer, whisper_model = load_models()

def clean_lyrics(text):
    # 1. Hepsini küçük harfe çevir (Türkçe karakter desteğiyle)
    text = text.lower()

    # 2. Whisper'ın meşhur "Altyazı M.K" ve benzeri varyasyonlarını temizle
    # 'altyazı' ile başlayan veya 'm.k.' içeren kalıpları hedef alır
    text = re.sub(r"altyazı\s*m\.k\.", "", text)
    text = re.sub(r"m\.k\.", "", text)
    text = re.sub(r"\baltyazı\b", "", text)
    
    # 3. Yabancı dildeki halüsinasyonları ve anlamsız karakterleri temizle
    # Sadece Türkçe harfler, sayılar ve seçtiğin noktalama işaretlerini bırakır
    # [^...] -> Parantez içindekiler DIŞINDAKİ her şeyi siler
    text = re.sub(r"[^a-zçğıöşü0-9?.!,']", " ", text)

    # 4. Sadece tek harf kalan veya çok kısa anlamsız parçaları temizle (Opsiyonel)
    # "y perm" gibi kalıntılardan kurtulmak için
    words = text.split()
    words = [w for w in words if len(w) > 1 or w in ["o", "mu", "mı", "ki"]]
    text = " ".join(words)

    # 5. Fazla boşlukları temizle
    text = re.sub(r"\s+", " ", text).strip()

    return text


# 2. Dosya Yükleme
uploaded_file = st.file_uploader("Bir MP3 dosyası seç...", type=["mp3"])

if uploaded_file is not None:
    with open("temp_audio.mp3", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.audio(uploaded_file, format='audio/mp3')
    
    with st.spinner('Şarkı sözleri çıkarılıyor (Whisper)...'):
        # 3. Whisper Transkripsiyon
        result = whisper_model.transcribe("temp_audio.mp3", language="tr", task="transcribe", fp16=False)
        lyrics_text = result['text']
        
        # 4. Duygu Tahmini ve Olasılıklar
        clean_text = clean_lyrics(lyrics_text)
        vec_text = vectorizer.transform([clean_text])
        print(f"lyrics_text: {lyrics_text}")
        print(f"clean_text -> {clean_text}")
        st.subheader("📝 Çıkarılan Şarkı Sözleri:")
        st.info(clean_text)
        st.code(clean_text)
        
        # Sadece en yüksek olanı değil, hepsinin yüzdesini alıyoruz
        prediction = model.predict(vec_text)[0]
        probabilities = model.predict_proba(vec_text)[0]
        classes = model.classes_
        
        # 5. Sonuçları Görselleştirme
        st.divider()
        st.subheader("📊 Analiz Sonuçları")
        
        # Emojiler
        emojis = {"mutlu": "😊", "üzgün": "😢", "aşk": "❤️", "öfke": "😠", "korku": "😨", "umut": "🌅", "melankoli": "🍷"}
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(label="Baskın Duygu", value=prediction.upper())
            st.header(f"Durum: {emojis.get(prediction, '✨')}")

        with col2:
            # Olasılıkları bir DataFrame'e koyup grafik çizelim
            prob_df = pd.DataFrame({
                'Duygu': classes,
                'Olasılık (%)': [round(p * 100, 2) for p in probabilities]
            }).sort_values(by='Olasılık (%)', ascending=False)
            
            if prob_df.iloc[0]['Olasılık (%)'] - prob_df.iloc[1]['Olasılık (%)'] < 5:
                dominant = "kararsız / karma duygu"


            st.write("Duygu Dağılımı:")
            st.bar_chart(prob_df.set_index('Duygu'))

    os.remove("temp_audio.mp3")