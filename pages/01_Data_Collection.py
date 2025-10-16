import streamlit as st
import pandas as pd
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="BurgerKing AI Analysis | Data",
    page_icon="📊",
    layout="wide"
)

# --- Data Loading ---
# Cached function to load the dataset
@st.cache_data
def load_data(filepath):
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    else:
        return None

DATA_FILE = "bk_data - burgerking_dataset_cleaned.csv"
df = load_data(DATA_FILE)

# --- Page Content ---
st.title("📊 Data Collection and Overview")
st.markdown("---")

# --- Data Collection Methodology ---
st.header("1. How the Data Was Collected")
st.image("https://placehold.co/1200x400/6B72FF/FFFFFF?text=Data+Gathering", use_column_width=True)

st.write("""
The dataset for this project was conceptualized based on the need to analyze both structured and unstructured data related to Burger King's operations in India. As outlined in the problem statement, the data collection strategy involved:

- **Web Scraping & APIs:** Gathering structured information such as menu items, pricing, and promotional offers from public sources like Burger King's official website and food delivery platforms (e.g., Zomato, Swiggy).
- **Unstructured Text Analysis:** Collecting customer reviews and sentiment from the same platforms to understand public perception and feedback on products and services.

The result is a consolidated CSV file, `bk_data - burgerking_dataset_cleaned.csv`, which simulates this collected data and serves as the foundation for our analysis.
""")

st.markdown("---")

# --- Dataset Overview Section ---
st.header("2. Dataset Overview")

if df is not None:
    st.write("Here is a preview of the dataset used for training the sentiment analysis models.")

    # --- Key Metrics ---
    st.subheader("Key Metrics")
    total_reviews = len(df)
    num_cities = df['City'].nunique()
    avg_rating = df['Rating'].astype(float).mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Reviews Analyzed", f"{total_reviews}")
    col2.metric("Number of Cities", f"{num_cities}")
    col3.metric("Average Customer Rating", f"{avg_rating:.2f} / 5")

    # --- Data Preview ---
    st.subheader("Data Preview")
    st.dataframe(df.head())

    # --- Feature Breakdown ---
    st.subheader("Feature Breakdown")
    st.write("The dataset contains the following columns:")
    
    features = {
        "**Price**": "The price of the menu item in Indian Rupees (₹). This is a key numerical feature for analyzing pricing strategy.",
        "**Calories**": "The approximate calorie count of the menu item. Used to understand health-related customer preferences.",
        "**Rating**": "The customer rating for the specific transaction or item, on a scale of 1 to 5.",
        "**Category**": "The menu category the item belongs to (e.g., 'Whopper', 'Snacks', 'Beverages'). This is a categorical feature.",
        "**Offer_Type**": "The type of promotion applied, if any (e.g., 'Discount', 'BOGO', 'Combo').",
        "**City**": "The Indian city where the transaction or review originated. This is our sensitive feature for the fairness audit.",
        "**Review_Text**": "The unstructured text of the customer's review. This is the primary input for our NLP sentiment model."
    }
    
    for feature, description in features.items():
        st.markdown(f"- {feature}: {description}")

else:
    st.error(
        f"**Dataset not found!** 🚨\n\n"
        f"Please make sure the `{DATA_FILE}` is in the same directory as your `Home.py` file."
    )

st.sidebar.success("You are on the Data Collection page.")
