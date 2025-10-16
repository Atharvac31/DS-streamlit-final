import streamlit as st
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="BurgerKing AI Analysis | Models",
    page_icon="🤖",
    layout="wide"
)

# --- Page Content ---
st.title("🤖 Model Selection and Comparison")
st.markdown("---")

# --- Candidate Models Section ---
st.header("1. Candidate Models")
st.image("https://placehold.co/1200x400/FFC107/FFFFFF?text=Training+ML+Models", use_column_width=True)
st.write("""
To tackle the sentiment prediction task, three different classification models were trained and evaluated. Each model offers a unique approach to learning patterns from the data. The goal was to find the model that could most accurately predict customer sentiment ('Positive', 'Neutral', 'Negative') based on the provided features.
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Logistic Regression")
    st.write("""
    A foundational linear model that is fast and highly interpretable. It works by finding a linear boundary to separate the different sentiment classes. It's a great baseline to measure more complex models against.
    """)

with col2:
    st.subheader("Random Forest")
    st.write("""
    An ensemble model that builds multiple decision trees and merges their predictions. It's robust, handles complex interactions between features well, and is less prone to overfitting than a single decision tree.
    """)

with col3:
    st.subheader("XGBoost (Extreme Gradient Boosting)")
    st.write("""
    A powerful and efficient implementation of gradient boosting. It builds trees sequentially, with each new tree correcting the errors of the previous one. It is renowned for its high performance and is a popular choice in machine learning competitions. 
    """)

st.markdown("---")

# --- Performance Comparison Section ---
st.header("2. Performance Comparison")
st.write("""
All three models were trained on the same dataset and evaluated using standard classification metrics. The results below are based on the model's performance on the unseen test set.
""")

# Data from the classification reports
data = {
    'Model': ['Logistic Regression', 'Random Forest', 'XGBoost'],
    'Accuracy': [0.7000, 0.6500, 0.7875],
    'Avg. Precision': [0.80, 0.43, 0.85],
    'Avg. Recall': [0.80, 0.45, 0.86],
    'Avg. F1-Score': [0.79, 0.44, 0.85]
}
df_results = pd.DataFrame(data)

# Display the styled dataframe
st.dataframe(
    df_results.style
    .highlight_max(axis=0, color='#90EE90') # Light green for max values
    .format({
        'Accuracy': '{:.2%}',
        'Avg. Precision': '{:.2f}',
        'Avg. Recall': '{:.2f}',
        'Avg. F1-Score': '{:.2f}'
    }),
    use_container_width=True
)

st.markdown("---")

# --- The Verdict Section ---
st.header("3. The Verdict: Why XGBoost is the Best Model")
st.success("""
**Winner: XGBoost**

With an accuracy of **78.75%** and superior performance across all average metrics (Precision, Recall, and F1-Score), **XGBoost** was clearly the best-performing model for this task.
""")

st.write("But why did it perform so much better, especially compared to Random Forest?")

colA, colB = st.columns(2)

with colA:
    st.subheader("🆚 vs. Logistic Regression")
    st.write("""
    Logistic Regression is a linear model, meaning it tries to separate data with a straight line (or plane). Our data, which combines text, price, and categorical features, has complex, non-linear relationships. 
    
    For example, a high price might be negative for a 'Snack' but acceptable for a 'Whopper' combo. XGBoost's tree-based structure can easily capture these intricate, conditional patterns that a linear model cannot.
    """)

with colB:
    st.subheader("🆚 vs. Random Forest")
    st.write("""
    While both are tree-based ensemble models, their learning methods differ. Random Forest builds many independent trees (a "forest") and averages their results. This is effective but can be outperformed.

    XGBoost builds trees **sequentially**. Each new tree is trained to fix the specific mistakes the previous trees made. This focused, iterative approach allows it to build a much more powerful and nuanced final model, which is reflected in its higher performance metrics on this dataset.
    """)

st.sidebar.success("You are on the Model Comparison page.")
