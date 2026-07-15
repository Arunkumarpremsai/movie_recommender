import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity

class HybridRecommender:
    def __init__(self, models_dir='models'):
        print("Loading models...")
        self.svd_model = joblib.load(f'{models_dir}/svd_model.pkl')
        self.tfidf_vectorizer = joblib.load(f'{models_dir}/tfidf_vectorizer.pkl')
        self.tfidf_matrix = joblib.load(f'{models_dir}/tfidf_matrix.pkl')
        self.movies_df = pd.read_pickle(f'{models_dir}/movies_data.pkl')
        
        # Create reverse mapping of movie titles to indices for fast lookup
        self.indices = pd.Series(self.movies_df.index, index=self.movies_df['title']).drop_duplicates()
        
        # Pre-calculate cosine similarity matrix (Note: For very large datasets, calculate this on the fly to save memory)
        print("Calculating cosine similarity matrix...")
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        print("Hybrid Recommender initialized successfully.")

    def get_cf_predictions(self, user_id, n_recommendations=10):
        """Get collaborative filtering predictions for a user"""
        # Get all movie IDs
        all_movie_ids = self.movies_df['movieId'].unique()
        
        # Get predictions for all movies
        predictions = []
        for movie_id in all_movie_ids:
            pred = self.svd_model.predict(user_id, movie_id)
            predictions.append((movie_id, pred.est))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations * 2]  # Get more to allow for blending

    def get_cb_recommendations(self, movie_title, n_recommendations=10):
        """Get content-based recommendations for a specific movie"""
        if movie_title not in self.indices:
            return []
            
        idx = self.indices[movie_title]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort by similarity
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N similar movies (excluding the movie itself)
        sim_scores = sim_scores[1:n_recommendations + 1]
        
        # Return list of (movieId, similarity_score)
        movie_indices = [i[0] for i in sim_scores]
        scores = [i[1] for i in sim_scores]
        
        result = []
        for i, idx in enumerate(movie_indices):
            movie_id = self.movies_df.iloc[idx]['movieId']
            result.append((movie_id, scores[i]))
            
        return result

    def recommend(self, user_id, movie_title=None, n_recommendations=10, alpha=0.7):
        """
        Generate hybrid recommendations
        alpha: Weight for CF (0-1). 1-alpha is weight for CBF.
        """
        # Get CF scores
        cf_predictions = self.get_cf_predictions(user_id, n_recommendations * 2)
        
        # Normalize CF scores to 0-1
        if cf_predictions:
            max_cf = max(score for _, score in cf_predictions)
            min_cf = min(score for _, score in cf_predictions)
            # Avoid division by zero
            range_cf = max_cf - min_cf if max_cf != min_cf else 1
            cf_scores = {mid: (score - min_cf) / range_cf for mid, score in cf_predictions}
        else:
            cf_scores = {}

        # Get CBF scores if movie_title is provided
        if movie_title:
            cb_predictions = self.get_cb_recommendations(movie_title, n_recommendations * 2)
            # CBF scores are already 0-1 from cosine similarity
            cb_scores = {mid: score for mid, score in cb_predictions}
        else:
            cb_scores = {}

        # Combine scores
        all_movie_ids = set(cf_scores.keys()).union(set(cb_scores.keys()))
        
        hybrid_scores = []
        for movie_id in all_movie_ids:
            cf_score = cf_scores.get(movie_id, 0)
            cb_score = cb_scores.get(movie_id, 0)
            
            # If no CBF signal, rely entirely on CF (and vice versa)
            if not cb_scores:
                final_score = cf_score
            else:
                final_score = alpha * cf_score + (1 - alpha) * cb_score
                
            hybrid_scores.append((movie_id, final_score, cf_score, cb_score))
        
        # Sort by hybrid score
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Get top N recommendations
        top_movies = hybrid_scores[:n_recommendations]
        
        # Format response
        recommendations = []
        for movie_id, score, cf_s, cb_s in top_movies:
            movie_info = self.movies_df[self.movies_df['movieId'] == movie_id].iloc[0]
            recommendations.append({
                'movieId': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'hybrid_score': round(score, 4),
                'cf_score': round(cf_s, 4),
                'cb_score': round(cb_s, 4)
            })
        
        return recommendations