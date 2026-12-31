
import streamlit as st
import joblib

model = joblib.load("fake_job_model.pkl")

st.set_page_config(
    page_title="AI Fake Job Detection",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #eaf0f8;
    color: #172b4d;
}

header {
    background-color: #eaf0f8 !important;
}

.main-title {
    color: #102b50;
    text-align: center;
    font-size: 36px;
    font-weight: 800;
}

.subtitle {
    color: #334b68;
    text-align: center;
    font-size: 18px;
}

.stMarkdown, .stMarkdown p, label {
    color: #172b4d !important;
}

textarea {
    background-color: #ffffff !important;
    color: #172b4d !important;
    border: 2px solid #54749b !important;
}

.stTextArea label {
    color: #102b50 !important;
    font-weight: bold !important;
}

div.stButton > button {
    background-color: #123c69 !important;
    color: white !important;
    border: none;
    border-radius: 10px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #245b91 !important;
    color: white !important;
}

[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #b8c9dc;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #172b4d !important;
}

[data-testid="stMetricValue"] {
    color: #123c69 !important;
}

.stAlert {
    border-radius: 10px;
}

.footer {
    text-align: center;
    color: #334b68;
    font-size: 15px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="main-title">🔍 AI Fake Job Detection System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI-Powered Fake Online Job and Internship Detection</p>',
    unsafe_allow_html=True
)

st.divider()

st.info("Analyze job descriptions and identify suspicious job postings.")

job_text = st.text_area(
    "📋 Enter Job / Internship Description",
    height=250,
    placeholder="Paste the complete job description here..."
)

if st.button("🔍 Detect Job", use_container_width=True):
    if not job_text.strip():
        st.warning("Please enter a job description.")
    else:
        prediction = model.predict([job_text])[0]
        probabilities = model.predict_proba([job_text])[0]
        fake_probability = probabilities[1] * 100

        st.subheader("📊 Detection Result")

        if prediction == 1:
            st.error("🚨 Suspicious / Potentially Fake Job")
        else:
            st.success("✅ Likely Genuine Job")

        st.metric(
            "Estimated Fraud Risk",
            f"{fake_probability:.1f}%"
        )

        st.progress(int(fake_probability))

        st.warning(
            "AI prediction is not proof of fraud. "
            "Always verify the company through official sources. "
            "Never pay registration fees for a job."
        )

st.divider()

st.markdown(
    '<p class="footer">Developed using Python, Machine Learning and Streamlit</p>',
    unsafe_allow_html=True
)
