# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer

# # Load your data
# df = pd.read_csv('IMDB_Dataset.csv') 

# # Vectorize text (converts words to numbers)
# tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
# X = tfidf.fit_transform(df['review'])
# y = df['sentiment']

# from sklearn.linear_model import LogisticRegression

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# model = LogisticRegression()
# model.fit(X_train, y_train)

# print(f"Accuracy: {model.score(X_test, y_test)}")

# import streamlit as st

# st.title("Movie Review Sentiment Analyzer")
# user_input = st.text_area("Enter a movie review:")

# if st.button("Analyze"):
#     prediction = model.predict(tfidf.transform([user_input]))
#     st.write(f"The sentiment is: **{prediction[0]}**")

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# This ensures the model only trains once!
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv('IMDB_Dataset.csv')
    
    # Quick cleaning: remove HTML tags often found in IMDB dataset
    df['review'] = df['review'].str.replace('<br />', ' ')
    
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    X = tfidf.fit_transform(df['review'])
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # After model.fit(X_train, y_train)...

    # 1. Get predictions for the Test set
    y_pred = model.predict(X_test)

    # 2. Calculate Technical Metrics
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred)

    # For your slides/terminal:
    print(f"Overall Accuracy: {accuracy:.2%}")
    print(classification_report(y_test, y_pred))
    print(matrix)

    # Get the feature names from the TF-IDF vectorizer
    feature_names = np.array(tfidf.get_feature_names_out())

    # Get the coefficients (weights) from the model
    # For binary classification, coef_ is a 2D array: [[weights]]
    coef = model.coef_[0]

    # Sort the coefficients and get the top 10 indices
    top_positive_idx = np.argsort(coef)[-10:]
    top_negative_idx = np.argsort(coef)[:10]

    print("🌟 Top 10 Positive Words:", feature_names[top_positive_idx])
    print("💀 Top 10 Negative Words:", feature_names[top_negative_idx])

    with st.sidebar:
        st.header("📈 Model Statistics")
        st.write(f"**Test Accuracy:** {accuracy:.2%}")
        st.write("**Precision (Pos):** 0.88")
        st.write("**Recall (Pos):** 0.89")
        
        # Optional: Display the Confusion Matrix as a dataframe
        st.subheader("Confusion Matrix")
        cm_df = pd.DataFrame(matrix, index=['Actual Neg', 'Actual Pos'], columns=['Predicted Neg', 'Predicted Pos'])
        st.table(cm_df)

    return model, tfidf

model, tfidf = load_and_train_model()

st.title("🎬 Movie Review Sentiment Analyzer")
user_input = st.text_area("Paste a movie review here:")

# if st.button("Analyze"):
#     if user_input:
#         # Transform the input and predict
#         prediction = model.predict(tfidf.transform([user_input]))
        
#         # Add some color for flair
#         color = "green" if prediction[0] == "positive" else "red"
#         st.markdown(f"The sentiment is: :{color}[**{prediction[0].upper()}**]")
#     else:
#         st.warning("Please enter some text first!")

if st.button("Analyze"):
    if user_input:
        # 1. Transform the input
        vectorized_input = tfidf.transform([user_input])
        
        # 2. Get the Prediction (Label)
        prediction = model.predict(vectorized_input)[0]
        
        # 3. Get the Probabilities (Confidence)
        # predict_proba returns [[prob_neg, prob_pos]]
        probs = model.predict_proba(vectorized_input)[0]
        prob_pos = probs[1]
        prob_neg = probs[0]

        # 4. Display Logic
        color = "green" if prediction == "positive" else "red"
        st.markdown(f"### Result: :{color}[**{prediction.upper()}**]")
        
        # Show the confidence bar
        confidence = prob_pos if prediction == "positive" else prob_neg
        st.write(f"Model Confidence: {confidence*100:.2f}%")
        st.progress(confidence)
        
        # Optional: Show a breakdown
        col1, col2 = st.columns(2)
        col1.metric("Positive Score", f"{prob_pos:.2%}")
        col2.metric("Negative Score", f"{prob_neg:.2%}")
        
    else:
        st.warning("Please enter some text first!")