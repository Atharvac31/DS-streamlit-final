import streamlit as st

# --- Page Configuration ---
st.set_page_config(
    page_title="BurgerKing AI Analysis | Insights",
    page_icon="💡",
    layout="wide"
)

# --- Page Content ---
st.title("💡 Key Insights & Real-World Impact")
st.markdown("---")

st.header("1. What Did We Learn?")
st.write("""
This project went beyond just building a model; it created a framework for understanding and trusting AI-driven decisions. Here are the most critical insights we gained from the data:
""")

# --- Key Insights Section ---
col1, col2, col3 = st.columns(3)

with col1:
    st.info("#### Insight 1: Sentiment is Complex")
    st.write("""
    Customer sentiment is not driven by one single factor. The success of the **XGBoost model** proves that sentiment is a complex interplay between **price, promotions, item category, and the specific words** used in reviews. A simple linear model couldn't capture these nuances, but the tree-based ensemble succeeded.
    """)

with col2:
    st.warning("#### Insight 2: Models Can Be Biased")
    st.write("""
    The most significant finding was the **geographical bias** in the original model. It was significantly more likely to predict 'Positive' sentiment for certain cities (like Kolkata) than for others (like Jaipur). Deploying such a model could lead to flawed marketing decisions and inequitable resource allocation.
    """)

with col3:
    st.success("#### Insight 3: Bias Can Be Mitigated")
    st.write("""
    Using fairness-aware machine learning techniques (`ExponentiatedGradient`), we were able to **drastically reduce the demographic parity difference by nearly 70%** (from 57% down to 18%). This proves that we can build not just accurate, but also more ethical and responsible AI systems.
    """)

st.markdown("---")

# --- Real-World Problem Solving Section ---
st.header("2. How Does This Solve a Real-World Problem?")
st.image("https://placehold.co/1200x400/28a745/ffffff?text=From+Data+to+Decisions", use_column_width=True)
st.write("""
The ultimate goal of this project was to provide actionable recommendations for a QSR brand like Burger King. Here’s how these insights translate into tangible business strategies:
""")

st.subheader("Actionable Recommendation 1: Hyper-Targeted Marketing")
st.write("""
- **Problem:** A single, nationwide marketing campaign might not be effective.
- **Solution:** Use the sentiment model to understand what drives positive sentiment in **specific cities**. For example, if 'BOGO' offers are highly successful in Pune but 'Combo' discounts drive positive sentiment in Delhi, marketing budgets can be allocated more effectively. The model acts as a city-level focus group, running 24/7.
""")

st.subheader("Actionable Recommendation 2: Proactive Operational Improvements")
st.write("""
- **Problem:** How can a national brand identify specific operational issues at a single store?
- **Solution:** By analyzing the features driving **negative sentiment** (using SHAP explainability), the company can pinpoint recurring issues. If reviews from a Bangalore location frequently contain words like "cold," "soggy," or "late," it signals a potential quality control or delivery issue at that specific branch, which can then be addressed proactively.
""")

st.subheader("Actionable Recommendation 3: Data-Driven Menu and Pricing Strategy")
st.write("""
- **Problem:** Are new menu items successful? Is the pricing right?
- **Solution:** Continuously feed new review data into the model. If a new, high-priced 'Whopper' variant consistently receives 'Negative' sentiment predictions where `Price` is the main negative driver (as shown by SHAP), it's a strong indicator that the price point is too high for that market.
""")

st.subheader("Actionable Recommendation 4: Building Customer Trust with Responsible AI")
st.write("""
- **Problem:** How can a brand ensure it treats all its customers equitably?
- **Solution:** By using the **fairness-mitigated model**, Burger King can get a more balanced and unbiased view of customer satisfaction across all regions. This prevents over-investing in "favored" cities and neglecting others, leading to a more equitable customer experience and building long-term brand loyalty and trust. 
""")
st.markdown("---")
st.success("This concludes the project, demonstrating a complete workflow from data collection to the deployment of a responsible, explainable, and actionable AI solution.")
st.sidebar.success("You are on the Insights & Impact page.")
