import streamlit as st

# --- Page Configuration ---
st.set_page_config(
    page_title="BurgerKing AI Analysis | Home",
    page_icon="🍔",
    layout="wide"
)

# --- Page Content ---

st.title("🍔 A Data-Driven Analysis of Burger King's Digital Strategy")
st.markdown("---")

# --- Problem Statement Section ---
st.header("1. The Problem Statement")
st.image("https://placehold.co/1200x400/FF6B6B/FFFFFF?text=Analyzing+Digital+Footprints", use_column_width=True)

st.write("""
In today’s fast-paced digital economy, Quick Service Restaurant (QSR) brands like Burger King are increasingly harnessing the power of social media platforms and online consumer data to shape brand perception, enhance customer loyalty, and drive footfall as well as online orders. Burger King, a globally recognized fast-food chain, has developed a strong digital persona through bold advertising campaigns, meme-centric marketing, and promotional offers targeting the tech-savvy consumer base in India and abroad. 

However, while the brand enjoys high visibility, there is limited consolidated research evaluating how effective Burger King’s digital outreach, menu strategies, offers, and customer sentiment are in driving its overall market performance, especially in comparison to rivals like McDonald's or Domino’s.
""")

st.subheader("Project Aim")
st.write("""
This project aims to conduct a comprehensive data-driven analysis of Burger King’s digital and customer engagement landscape, combining structured data (menu items, pricing, store locations, offers) and unstructured data (customer reviews and social media sentiment) to derive insights. The study will involve web scraping and API-based data collection from platforms such as Burger King’s official website, Zomat, Swiggy, and Twitter. Using NLP and sentiment analysis techniques, the project will assess user feedback on menu items, promotional campaigns, and service experience.
""")

st.markdown("---")

# --- Applications Section ---
st.header("2. Real-World Applications")
st.write("Why does this analysis matter? The insights from this project can directly inform critical business decisions in the highly competitive QSR industry.")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("🎯 **Targeted Marketing**")
    st.write("Understand which offers (`BOGO`, `Discount`, `Combo`) resonate most with customers in specific cities. This allows for hyper-targeted, cost-effective marketing campaigns.")

with col2:
    st.success("📈 **Dynamic Pricing Strategy**")
    st.write("Analyze the relationship between price, calories, and customer sentiment. Identify opportunities to adjust prices based on perceived value, rather than just cost.")

with col3:
    st.warning("💡 **Menu Optimization**")
    st.write("Identify which menu items consistently receive positive or negative feedback. This data can guide decisions on promoting popular items or discontinuing underperformers.")

st.markdown("---")

# --- Ethics Section ---
st.header("3. The Need for Responsible AI")
st.write("""
As we leverage customer data to build predictive models, we must be vigilant about the ethical implications. An AI model is only as good and as fair as the data it's trained on. Failure to consider ethics can lead to biased outcomes and erode customer trust.
""")

st.error("""
**The Core Ethical Challenge: Unintended Bias**

Our dataset includes customer data from various cities across India. A key risk is that the model could develop a **geographical bias**. For example, if the data from one city contains disproportionately more negative reviews due to localized service issues, the model might incorrectly learn to associate that city with poor sentiment in general.

This could lead to unfair business decisions, such as:
- **Reduced Marketing Spend:** Unfairly penalizing a city by showing fewer promotions because the model predicts lower engagement.
- **Flawed Insights:** Leading management to believe a product is failing in one city when the issue is actually service-related.

This project explicitly addresses this risk by conducting a **Fairness Audit** to measure bias and implementing a **Mitigation Strategy** (`ExponentiatedGradient`) to create a fairer, more equitable model.
""")

st.sidebar.success("You are on the Home Page.")
