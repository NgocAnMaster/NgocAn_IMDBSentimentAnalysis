# 🎬 Movie Review Sentiment Analyzer

A "complete product" mini-project that performs **Sentiment Analysis** on movie reviews using Machine Learning. This app classifies reviews as **Positive** or **Negative** and provides a confidence score.

## 🚀 Features
* **Real-time Analysis:** Type or paste any movie review to see the sentiment instantly.
* **Confidence Metrics:** Uses `predict_proba` to show how certain the model is about its classification.
* **Optimized Performance:** Uses `@st.cache_resource` to ensure the model only trains once upon startup.
* **Modern UI:** Built with Streamlit for a clean, interactive web interface.

## 🛠️ Technical Stack
* **Language:** Python 3.x
* **ML Library:** Scikit-Learn (Logistic Regression + TF-IDF Vectorization)
* **Data Handling:** Pandas
* **Web Framework:** Streamlit
* **Dataset:** [IMDb 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmiprasannak/imdb-dataset-of-50k-movie-reviews)

## 📦 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/sentiment-analysis-project.git](https://github.com/your-username/sentiment-analysis-project.git)
   cd sentiment-analysis-project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add the Dataset:**
   Place the `IMDB_Dataset.csv` file in the root directory of the project.

4. **Run the App:**
   ```bash
   streamlit run codinganalysissentiment.py
   ```

## 📊 Model Performance
The current model utilizes a **Logistic Regression** classifier with a **TF-IDF Vectorizer** (5,000 max features). It achieves approximately **88-90% accuracy** on the IMDb test split.
