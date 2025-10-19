import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from expense_model import train_models, predict

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="💖 Personal Expense Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# Link External CSS
# -------------------------------
with open("style.html", "r") as f:
    st.markdown(f.read(), unsafe_allow_html=True)

# -------------------------------
# Title & Description
# -------------------------------
st.markdown("<h1 style='text-align:center; color:#ffb7b2;'>💖 Personal Expense Predictor 💖</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#cdb4db;'>Upload a CSV with columns: <b>Date, Category, Amount, Income (optional)</b></p>",
    unsafe_allow_html=True
)

# -------------------------------
# File Uploader
# -------------------------------
uploaded = st.file_uploader("Upload your CSV", type=['csv'])

if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("📊 Data Preview")
    st.dataframe(df.head(), width=900, height=250)

    # -------------------------------
    # Train Models
    # -------------------------------
    if 'models_trained' not in st.session_state:
        st.session_state.models_trained = False

    if st.button("Train Models") and not st.session_state.models_trained:
        st.session_state.lr, st.session_state.rf = train_models(df)
        st.session_state.models_trained = True
        st.success("✅ Models trained successfully!")

    # -------------------------------
    # Predict Expenses
    # -------------------------------
    if st.session_state.models_trained:
        income = st.number_input("Enter expected income for next period", min_value=0.0)
        if st.button("Predict Expense"):
            lr_pred = predict(st.session_state.lr, income)
            rf_pred = predict(st.session_state.rf, income)

            st.markdown("### 💰 Predicted Expenses")
            st.markdown(f"<span style='color:#ff9ff3;'>Linear Regression:</span> ₹{lr_pred:.2f}", unsafe_allow_html=True)
            st.markdown(f"<span style='color:#fbc7d4;'>Random Forest:</span> ₹{rf_pred:.2f}", unsafe_allow_html=True)

            # -------------------------------
            # Category Pie Chart
            # -------------------------------
            if 'Category' in df.columns:
                st.subheader("📌 Category-wise Expense Distribution")
                fig, ax = plt.subplots(figsize=(6,6))
                pastel_colors = ['#ffb3c1', '#cdb4db', '#a0e7e5', '#b5ead7', '#fbc7d4', '#ffdac1']
                df.groupby('Category')['Amount'].sum().plot.pie(
                    autopct='%1.1f%%',
                    ax=ax,
                    colors=pastel_colors,
                    startangle=140,
                    shadow=True
                )
                ax.set_ylabel('')
                st.pyplot(fig)

else:
    st.info("⚠️ Please upload your CSV file to begin.")

# -------------------------------
# Footer Tip
# -------------------------------
st.markdown("---")
st.markdown("<p style='color:#cdb4db; text-align:center;'>💡 Tip: Upload a CSV to see your expenses predicted instantly! 🌸</p>", unsafe_allow_html=True)
