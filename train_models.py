import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from custom_estimator import PreprocEstimator # <-- Correctly imports from your custom file

print("--- Starting Model Training and Regeneration Script ---")

try:
    # Load the dataset
    df = pd.read_csv("bk_data - burgerking_dataset_cleaned.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("ERROR: 'bk_data - burgerking_dataset_cleaned.csv' not found. Please make sure it's in the same directory.")
    exit()

# --- 1. Data Cleaning (Consistent with your notebook) ---
# Safely convert numeric columns, removing non-digit characters and filling missing values with the median
for col in ["Price", "Calories", "Rating"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(r"[^0-9\.]", "", regex=True), errors="coerce")
        df[col] = df[col].fillna(df[col].median())

# Fill missing text reviews with an empty string
df["Review_Text"] = df["Review_Text"].fillna("")

# --- 2. Feature Engineering & Sentiment Column ---
# Define conditions for positive sentiment based on offers or premium status
positive_conditions = df["Offer_Description"].str.contains("buy 1 get 1|free", case=False, na=False) | (df["Is_Premium"] == 1)

# Define conditions for negative sentiment based on high price and low calories
price_threshold = df["Price"].quantile(0.75)
calorie_threshold = df["Calories"].quantile(0.25)
negative_conditions = (df["Price"] >= price_threshold) & (df["Calories"] <= calorie_threshold)

# Assign sentiment labels
df["Sentiment_New"] = "neutral"
df.loc[positive_conditions, "Sentiment_New"] = "positive"
df.loc[negative_conditions, "Sentiment_New"] = "negative"

# --- 3. Define Columns & Split Data ---
target_col = 'Sentiment_New'
text_col = 'Review_Text'
numeric_cols = ["Price", "Calories", "Rating"]
categorical_cols = ["Category", "Offer_Type", "City"]
sensitive_feature = "City"

X = df[numeric_cols + categorical_cols + [text_col]].copy()
y = df[target_col].copy()

# Encode the string labels ('negative', 'neutral', 'positive') into integers (0, 1, 2)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)
print("Data cleaned and split.")

# --- 4. Preprocessing Pipeline ---
from sklearn.feature_extraction.text import TfidfVectorizer

# Define the text vectorizer
tfidf = TfidfVectorizer(max_features=1000, stop_words="english")

# Create a preprocessor to handle numeric, categorical, and text data differently
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("text", tfidf, text_col)
    ],
    remainder="drop"
)

# --- 5. Train and Select Best Model ---
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
}

fitted_models = {}
# Train each model using a pipeline that includes SMOTE for handling class imbalance
for name, clf in models.items():
    pipe = ImbPipeline([
        ("preproc", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("clf", clf)
    ])
    pipe.fit(X_train, y_train)
    fitted_models[name] = pipe

# Select the model with the highest accuracy
accs = {n: accuracy_score(y_test, m.predict(X_test)) for n, m in fitted_models.items()}
best_name = max(accs, key=accs.get)
best_model = fitted_models[best_name]

print(f"Best model selected: {best_name}")
# Save the best model pipeline to a file
joblib.dump(best_model, "best_model_pipeline.joblib")
print("✅ 'best_model_pipeline.joblib' has been saved successfully.")

# --- 6. Train and Save Mitigated Model ---
# Convert the multiclass target to binary ('positive' vs. 'other') for the fairness algorithm
y_train_binary = (y_train == 2).astype(int) # 2 corresponds to 'positive' after label encoding
A_train = X_train[sensitive_feature].fillna("MISSING")

# Use a simple logistic regression as the base for the fairness-aware model
base_estimator = LogisticRegression(max_iter=1000)

# Wrap the preprocessor and estimator using your custom class
preproc_est = PreprocEstimator(preprocessor, base_estimator)

# Initialize the ExponentiatedGradient mitigator with a DemographicParity constraint
mitigator = ExponentiatedGradient(preproc_est, constraints=DemographicParity(), eps=0.01)

# Fit the fairness-aware model
mitigator.fit(X_train, y_train_binary, sensitive_features=A_train)
print("Mitigated model trained.")

# Save the mitigated model to a file
joblib.dump(mitigator, "mitigated_model.joblib")
print("✅ 'mitigated_model.joblib' has been saved successfully.")

print("\n--- All models have been regenerated. You can now run the Streamlit app. ---")

