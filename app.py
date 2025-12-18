import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

# 1. إعدادات واجهة المستخدم
st.set_page_config(page_title="كاشف الرسائل الاحتيالية", page_icon="🛡️", layout="centered")

# تحسين مظهر الواجهة بـ CSS بسيط
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #ff4b4b; color: white; }
    </style>
    """, unsafe_allow_html=True)

# 2. تحميل النموذج والـ Tokenizer
@st.cache_resource
def load_prediction_assets():
    # تحميل النموذج
    model = load_model('best_lstm_model_balanced.keras')
    # تحميل الـ Tokenizer
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

# محاولة تحميل الملفات
try:
    model, tokenizer = load_prediction_assets()
    assets_ready = True
except Exception as e:
    st.error(f"❌ لم يتم العثور على ملفات النموذج. تأكد من وجود 'best_lstm_model_balanced.keras' و 'tokenizer.pickle' بجانب هذا الملف.")
    assets_ready = False

# 3. تصميم الصفحة الرئيسية
st.title("🛡️ نظام كشف الاحتيال الإلكتروني (AI)")
st.subheader("تحقق من أمان بريدك الإلكتروني باستخدام الذكاء الاصطناعي")
st.write("قم بلصق نص الرسالة المشبوهة أدناه وسيقوم نموذج الـ LSTM بتحليلها فوراً.")

# مربع إدخال النص
email_input = st.text_area("نص الرسالة:", placeholder="مثال: Dear customer, your account is locked. Click here...", height=200)

if st.button("تحليل الآن"):
    if not email_input.strip():
        st.warning("الرجاء إدخال نص أولاً.")
    elif assets_ready:
        with st.spinner('جاري التحليل...'):
            # معالجة النص
            sequences = tokenizer.texts_to_sequences([email_input.lower()])
            padded = pad_sequences(sequences, maxlen=100, padding='post', truncating='post')
            
            # التنبؤ
            prediction = model.predict(padded, verbose=0)
            score = prediction[0][0]
            
            st.divider()
            
            # عرض النتيجة بناءً على الاحتمالية
            if score > 0.5:
                st.error(f"🚨 تحذير: هذه الرسالة غالباً **احتيالية (Phishing)**")
                st.metric(label="درجة خطورة الاحتيال", value=f"{score * 100:.2f}%")
                st.info("نصيحة: لا تضغط على أي روابط، وقم بحذف الرسالة فوراً.")
            else:
                st.success(f"✅ النتيجة: هذه الرسالة تبدو **آمنة (Safe)**")
                st.metric(label="درجة الأمان", value=f"{(1 - score) * 100:.2f}%")
                st.balloons()