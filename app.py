import pandas as pd
import streamlit as st
import joblib

df = pd.read_csv('/Users/timurchiks/Desktop/kimep/df.csv')
kmeans = joblib.load('/Users/timurchiks/Desktop/kimep/kmeans.joblib')
scaler = joblib.load('/Users/timurchiks/Desktop/kimep/scaler.joblib')

st.markdown("### 🧾 Определить кластер животного по весу и возрасту")

age_input = st.number_input("Возраст (мес)", min_value=1, max_value=60, value=12)
weight_input = st.number_input("Вес (кг)", min_value=10, max_value=1000, value=300)

if st.button("Определить кластер"):
    input_scaled = scaler.transform([[age_input, weight_input]])
    predicted_cluster = kmeans.predict(input_scaled)[0]

    cluster_names = {
        0: "🐂 Взрослая особь (24+ мес)",
        1: "🍼 Телёнок (младше 12 мес)",
        2: "🌿 Подросток (12–24 мес)"
    }

    feeding_plan = {
        0: "Основной рацион — 6-7 кг корма, витаминизированный",
        1: "Молочная смесь + сено (2 раза в день)",
        2: "Зерно и комбикорм ~3-4 кг/день"
    }

    st.success(f"Это животное относится к кластеру {predicted_cluster} — {cluster_names[predicted_cluster]}")
    st.info(f"💡 Рекомендация по кормлению: {feeding_plan[predicted_cluster]}")