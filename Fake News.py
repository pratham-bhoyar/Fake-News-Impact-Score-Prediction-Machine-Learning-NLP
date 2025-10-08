import streamlit as st
import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------- Load Dataset -----------------
@st.cache_data
def load_data():
    # Load your prepared dataset (replace with your CSV file)
    df = pd.read_csv("Fake_news_impact.csv")  
    return df

df = load_data()

# ----------------- Streamlit UI -----------------
st.title("Fake News Impact Score Prediction")
st.write("""
This app predicts the **Impact Score** of a fake news article based on:
- Natural language features (sentiment polarity, subjectivity, text length)  
- Social media metrics (shares, likes, comments)  
""")

# Show dataset
if st.checkbox("Show Sample Dataset"):
    st.dataframe(df.head(20))

# Correlation heatmap
if st.checkbox("Show Correlation Heatmap"):
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ----------------- Train Models -----------------
X = df[["text_length", "sentiment_polarity", "sentiment_subjectivity",
        "shares", "likes", "comments"]]
y = df["impact_score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Support Vector Regression (SVR)": SVR(kernel="rbf"),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}

# Show results
st.subheader("Model Performance")
st.write(pd.DataFrame(results).T)

# ----------------- Prediction Form -----------------
st.subheader("Try Your Own Prediction")

headline_input = st.text_input("Enter News Headline", "Breaking news: AI takes over jobs")
text_input = st.text_area("Enter News Text", "This is a fake article about AI taking over.")
shares_input = st.number_input("Shares", min_value=0, max_value=5000, value=100)
likes_input = st.number_input("Likes", min_value=0, max_value=10000, value=500)
comments_input = st.number_input("Comments", min_value=0, max_value=2000, value=50)

if st.button("Predict Impact Score"):
    # Extract features
    text_length = len(text_input.split())
    blob = TextBlob(text_input)
    sentiment_polarity = blob.sentiment.polarity
    sentiment_subjectivity = blob.sentiment.subjectivity

    user_features = np.array([[text_length, sentiment_polarity, sentiment_subjectivity,
                               shares_input, likes_input, comments_input]])

    # Use best model (Random Forest here)
    best_model = models["Random Forest Regressor"]
    best_model.fit(X_train, y_train)
    prediction = best_model.predict(user_features)[0]

    st.success(f"Predicted Impact Score: {round(prediction, 2)}")
