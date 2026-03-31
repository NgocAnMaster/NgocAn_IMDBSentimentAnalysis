import pandas as pd
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import shap

# 1. Load Data (subset for speed in this example)
df = pd.read_csv('IMDB_Dataset.csv').sample(1000, random_state=42) 
reviews = df['review'].tolist()
actual_labels = df['sentiment'].tolist()

# 2. Load Pre-trained DistilBERT optimized for Sentiment
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
classifier = pipeline("sentiment-analysis", model=model_name, tokenizer=model_name, device=0 if torch.cuda.is_available() else -1)

# 3. Get Predictions
results = classifier(reviews, truncation=True)
predictions = [res['label'].lower() for res in results]

# 4. Generate the Report (Matches your requested format)
print("--- Transformer Performance (DistilBERT) ---")
print(f"Accuracy: {accuracy_score(actual_labels, predictions):.2%}")
print(classification_report(actual_labels, predictions))

# 5. Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(actual_labels, predictions))

# 6. Top Positive/Negative Words (Using SHAP Explainer)
# This explains how the model "thinks" for a specific sample
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
explainer = shap.Explainer(pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, top_k=None))

# We explain the first 5 reviews to see which words 'pushed' the sentiment
shap_values = explainer(reviews[:5])
shap.plots.text(shap_values)