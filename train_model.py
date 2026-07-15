import pandas as pd
import numpy as np
from surprise import SVD, Dataset, Reader
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def train_and_save_models():
    print("Loading data...")
    # Ensure you have downloaded the MovieLens dataset and placed it in the 'data' folder
    ratings = pd.read_csv('data/ratings.csv')
    movies = pd.read_csv('data/movies.csv')
    
    print("Preprocessing data...")
    # Content-Based Preprocessing
    movies['content'] = movies['genres'].str.replace('|', ' ', regex=False) + ' ' + movies['title']
    
    # Collaborative Filtering Preprocessing
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset = data.build_full_trainset()
    
    print("Training Collaborative Filtering Model (SVD)...")
    svd_model = SVD(
        n_factors=100,
        n_epochs=20,
        lr_all=0.005,
        reg_all=0.02,
        random_state=42
    )
    svd_model.fit(trainset)
    
    print("Training Content-Based Model (TF-IDF)...")
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2)
    )
    tfidf_matrix = tfidf.fit_transform(movies['content'])
    
    print("Saving models and data...")
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(svd_model, 'models/svd_model.pkl')
    joblib.dump(tfidf, 'models/tfidf_vectorizer.pkl')
    joblib.dump(tfidf_matrix, 'models/tfidf_matrix.pkl')
    # Save the movies dataframe as a pickle for fast loading in API
    movies.to_pickle('models/movies_data.pkl')
    
    print("Training complete. Models saved to 'models/' directory.")

if __name__ == '__main__':
    train_and_save_models()