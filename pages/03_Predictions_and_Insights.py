import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np
from custom_estimator import PreprocEstimator 

# --- Page Configuration ---
st.set_page_config(
    page_title="BurgerKing AI Analysis | Predictions",
    page_icon="🔮",
    layout="wide"
)

st.set_option('deprecation.showPyplotGlobalUse', False)

# --- Define Feature Columns ---
# Define the exact columns the model was trained on to prevent errors
FEATURE_COLS = [
    "Price", "Calories", "Rating",
    "Category", "Offer_Type", "City",
    "Review_Text"
]

# --- Load Models and Explainer ---
# This function is cached so models are only loaded once
@st.cache_resource
def load_assets():
    try:
        best_model = joblib.load("best_model_pipeline.joblib")
        mitigated_model = joblib.load("mitigated_model.joblib")

        # --- SHAP Explainer Setup ---
        preprocessor = best_model.named_steps['preproc']
        clf = best_model.named_steps['clf']

        # Load and clean the background data for SHAP
        df_background = pd.read_csv("bk_data - burgerking_dataset_cleaned.csv")[FEATURE_COLS]
        for col in ["Price", "Calories", "Rating"]:
             if col in df_background.columns:
                df_background[col] = pd.to_numeric(
                    df_background[col].astype(str).str.replace(r"[^0-9\.]", "", regex=True),
                    errors="coerce"
                )
                df_background[col] = df_background[col].fillna(df_background[col].median())
        df_train_sample = df_background.sample(50, random_state=42)

        explainer = shap.KernelExplainer(
            lambda x: clf.predict_proba(preprocessor.transform(pd.DataFrame(x, columns=FEATURE_COLS))),
            df_train_sample
        )
        return best_model, mitigated_model, explainer, preprocessor
    except (FileNotFoundError, AttributeError) as e:
        return None, None, None, None

best_model, mitigated_model, explainer, preprocessor = load_assets()

if best_model is None:
    st.error(
        "**Model assets not found or failed to load!** 🚨\n\n"
        "Please run the training script first from your project's root directory:\n"
        "`python train_models.py`"
    )
    st.stop()


# --- UI Layout ---
st.title("🔮 Live Predictions & AI Insights")
st.markdown("---")

# --- Sidebar for User Input ---
st.sidebar.header("📝 Predict New Sentiment")
category = st.sidebar.selectbox("Category", ['Whopper', 'Snacks', 'Sides', 'Desserts', 'Beverages'], key="pred_cat")
offer_type = st.sidebar.selectbox("Offer Type", ['Discount', 'BOGO', 'Combo', 'None'], key="pred_offer")
city = st.sidebar.selectbox("City", ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 'Pune', 'Ahmedabad', 'Jaipur', 'Chandigarh'], key="pred_city")
price = st.sidebar.slider("Price", 50.0, 500.0, 150.0, key="pred_price")
calories = st.sidebar.slider("Calories", 100.0, 1000.0, 400.0, key="pred_cal")
rating = st.sidebar.slider("Rating", 1.0, 5.0, 4.0, 0.1, key="pred_rating")
review_text = st.sidebar.text_area("Review Text", "The burger was amazing and the offer was great!", key="pred_review")

input_data = pd.DataFrame({
    'Price': [price], 'Calories': [calories], 'Rating': [rating],
    'Category': [category], 'Offer_Type': [offer_type], 'City': [city],
    'Review_Text': [review_text]
})[FEATURE_COLS]

# --- 1. Prediction Section ---
st.header("1. Sentiment Prediction")
col1, col2 = st.columns(2)
sentiment_labels = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}

# Best Model Prediction
pred_index = best_model.predict(input_data)[0]
prediction = sentiment_labels.get(pred_index, "Unknown")
prediction_proba = best_model.predict_proba(input_data)

with col1:
    st.subheader("🚀 Best Model (XGBoost)")
    st.metric("Predicted Sentiment", prediction)
    st.write("Probabilities:")
    st.write(pd.DataFrame(prediction_proba, columns=sentiment_labels.values(), index=["Prob."]))

# Mitigated Model Prediction
with col2:
    mitigated_pred_index = mitigated_model.predict(input_data)[0]
    mitigated_prediction = {0: "Other", 1: "Positive"}.get(mitigated_pred_index, "Unknown")
    st.subheader("🛡️ Mitigated Model (Fairness-Aware)")
    st.metric("Predicted Sentiment", mitigated_prediction)
    st.info("This model is optimized to reduce bias across different cities.")

st.markdown("---")

# --- 2. Explainability (SHAP & LIME) ---
st.header("2. Prediction Insights (SHAP)")
st.write("Why did the best model make this prediction? SHAP (SHapley Additive exPlanations) breaks down the contribution of each feature.")

try:
    input_data_transformed = preprocessor.transform(input_data)
    if hasattr(input_data_transformed, "toarray"):
        input_data_dense = input_data_transformed.toarray()
    else:
        input_data_dense = input_data_transformed

    feature_names = preprocessor.get_feature_names_out()
    shap_values = explainer.shap_values(input_data)

    explanation = shap.Explanation(
        values=shap_values[pred_index][0], base_values=explainer.expected_value[pred_index],
        data=input_data_dense[0], feature_names=feature_names
    )

    st.write(f"#### Waterfall Plot for '{prediction}' Sentiment")
    fig, ax = plt.subplots()
    shap.plots.waterfall(explanation, max_display=10, show=False)
    st.pyplot(fig, bbox_inches='tight')

except Exception as e:
    st.error(f"Could not generate SHAP plot. Error: {e}")

st.markdown("---")

# --- 3. Fairness Audit ---
st.header("3. Fairness Audit")
st.image("https://placehold.co/1200x400/FF6B6B/FFFFFF?text=Checking+for+Bias", use_column_width=True)
st.write("""
A crucial step in Responsible AI is to check if the model is fair. In our case, is the model biased towards or against certain cities? We measure this using **Demographic Parity**, which checks if the model predicts the 'Positive' outcome at similar rates for all cities. A large difference indicates bias.
""")

# Pre-calculated fairness metrics from the training script
fairness_data = {
    'Metric': ["Demographic Parity Difference", "Equalized Odds Difference"],
    'Best Model (XGBoost)': [0.5714, 0.4091],
    'Mitigated Model': [0.1818, 0.1136]
}
df_fairness = pd.DataFrame(fairness_data).set_index('Metric')

st.subheader("Bias Metrics Before vs. After Mitigation")
st.write("Lower values indicate a fairer model.")
st.dataframe(df_fairness.style.format('{:.2%}'))

st.error("""
**Insight:** The original XGBoost model had a very high bias (a **57.14%** difference in the rate it predicted 'Positive' between the most and least favored cities). This is a significant fairness issue.
""")
st.success("""
**Resolution:** After applying `ExponentiatedGradient`, a fairness mitigation technique, the bias was drastically reduced to **18.18%**. While not zero, this is a substantial improvement, creating a more equitable model.
""")

st.sidebar.success("You are on the Predictions page.")

