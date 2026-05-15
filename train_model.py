import pandas as pd
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


columns = ['sentiment', 'id', 'date', 'query_string', 'user', 'text']
print("Loading data...")
df = pd.read_csv('sentiment.csv', encoding='latin-1', names=columns)

df['sentiment'] = df['sentiment'].replace(4, 1)

df_pos = df[df['sentiment'] == 1].sample(50000, random_state=42)
df_neg = df[df['sentiment'] == 0].sample(50000, random_state=42)
df_subset = pd.concat([df_pos, df_neg])

X = df_subset['text']
y = df_subset['sentiment']

def clean_text(text):
    text = re.sub(r'@[A-Za-z0-9]+', '', text) 
    text = re.sub(r'https?:\/\/\S+', '', text) 
    text = re.sub(r'[^a-zA-Z]', ' ', text) 
    return text.lower()

X_cleaned = X.apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(X_cleaned, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2))),
    ('clf', LogisticRegression(max_iter=500))
])

print("Training the model pipeline...")
pipeline.fit(X_train, y_train)
print(f"Model Accuracy on Test Set: {pipeline.score(X_test, y_test):.4f}")


with open('model.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
print("Pipeline saved successfully as model.pkl")