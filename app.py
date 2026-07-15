from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from recommender import HybridRecommender

app = FastAPI(
    title="Hybrid Movie Recommender API",
    description="API for personalized movie recommendations using Collaborative and Content-Based Filtering",
    version="1.0.0"
)

# Initialize recommender on startup
# This loads the models into memory once
recommender = HybridRecommender()

class RecommendationRequest(BaseModel):
    user_id: int
    movie_title: str = None  # Optional: Provide a movie title to influence recommendations via content
    n_recommendations: int = 10
    alpha: float = 0.7       # Weight for CF (0.0 to 1.0)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Hybrid Movie Recommender API. Go to /docs to test the API."}

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": True}

@app.post("/recommend")
def get_recommendations(request: RecommendationRequest):
    """
    Get personalized movie recommendations.
    - If movie_title is provided, the system will blend CF predictions with CBF similarities.
    - If movie_title is not provided, the system will rely purely on Collaborative Filtering.
    """
    try:
        if request.alpha < 0 or request.alpha > 1:
            raise HTTPException(status_code=400, detail="Alpha must be between 0 and 1")
            
        recommendations = recommender.recommend(
            user_id=request.user_id,
            movie_title=request.movie_title,
            n_recommendations=request.n_recommendations,
            alpha=request.alpha
        )
        
        return {
            "user_id": request.user_id,
            "seed_movie": request.movie_title,
            "recommendations": recommendations
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)