import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import os
import urllib.request

# --- إعدادات الصفحة ---
st.set_page_config(page_title="كاشف الاحتيال الذكي", page_icon="🛡️")

# --- روابط الملفات (تأكد من مطابقة الإصدار v1.0 مع الـ Tag في GitHub) ---
MODEL_URL = "https://github.com/baraabaraa04405599-bit/Phishing-Detector-AI/releases/download/v1.0/best_lstm_model_balanced.keras"
MODEL_PATH = "best_lstm_model_balanced.keras"
TOKENIZER_PATH = "tokenizer.pickle"

# --- دالة تحميل النموذج ذكياً ---
@st.cache_resource
def load_ai_model():
    # إذا لم يكن الملف موجوداً (أول مرة تشغيل على السحاب)، قم بتحميله
    if not os.path.exists(MODEL_PATH):
        with st.spinner("جاري تحميل محرك الذكاء الاصطناعي... يرجى الانتظار"):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH)

# --- دالة تحميل الـ Tokenizer ---
@st.cache_resource
def load_tokenizer():
    with open(TOKENIZER_PATH, 'rb') as handle:
        return pickle.load(handle)

# تحميل الأدوات
try:
    model = load_ai_model()
    tokenizer = load_tokenizer()
except Exception as e:
    st.error(f"حدث خطأ في تحميل الملفات: {e}")
    st.stop()

# --- واجهة المستخدم ---
st.title("🛡️ نظام كشف الاحتيال الإلكتروني (AI)")
st.write("تحقق من أمان بريدك الإلكتروني باستخدام الذكاء الاصطناعي")

email_text = st.text_area("نص الرسالة:", placeholder="مثال: Dear customer, your account is locked. Click here...", height=200)

if st.button("تحليل الآن"):
    if email_text.strip() == "":
        st.warning("الرجاء إدخال نص لتحليله.")
    else:
        # 1. معالجة النص
        sequences = tokenizer.texts_to_sequences([email_text])
        padded = tf.keras.preprocessing.sequence.pad_sequences(sequences, maxlen=500)
        
        # 2. التنبؤ
        prediction = model.predict(padded)[0][0]
        
        # 3. عرض النتيجة
        st.divider()
        if prediction > 0.5:
            st.error(f"⚠️ تحذير: هذه الرسالة غالباً احتيالية (Phishing)")
            st.metric("درجة خطورة الاحتيال", f"{prediction * 100:.2f}%")
            st.info("نصيحة: لا تضغط على أي روابط، وقم بحذف الرسالة فوراً.")
        else:
            st.success(f"✅ النتيجة: هذه الرسالة تبدو آمنة (Safe)")
            st.metric("درجة الأمان", f"{(1 - prediction) * 100:.2f}%")