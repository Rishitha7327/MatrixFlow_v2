import json
import os
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict

from utils.db import users_col, ratings_col

router = APIRouter(prefix="/metrics", tags=["metrics"])

DEFAULT_METRICS_PATH = Path(__file__).resolve().parents[1] / "data" / "metrics.json"


def load_overall_metrics() -> dict:
    """
    Load model evaluation metrics from METRICS_PATH (or backend/data/metrics.json).
    """
    metrics_path = Path(os.getenv("METRICS_PATH", str(DEFAULT_METRICS_PATH)))
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found at {metrics_path}")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)

class MetricCF(BaseModel):
    ndcg_at_10: float
    precision_at_10: float

class MetricCTR(BaseModel):
    ndcg_at_10: float
    precision_at_10: float
    auc_roc: float
    log_loss: float
    ctr_at_10: float

class MetricHybrid(BaseModel):
    ndcg_at_10: float
    precision_at_10: float

class DatasetStats(BaseModel):
    n_users: int
    n_movies: int
    n_ratings: int
    sparsity: float

class ModelDetails(BaseModel):
    svd_k: int
    lr_features: int
    hybrid_alpha: float
    hybrid_beta: float

class MetricsResponse(BaseModel):
    cf_only: MetricCF
    ctr_only: MetricCTR
    hybrid: MetricHybrid
    dataset: DatasetStats
    model_details: ModelDetails

class UserStatsResponse(BaseModel):
    avg_rating: float
    n_rated: int
    top_genres: List[str]
    taste_vector: List[float]

@router.get("", response_model=MetricsResponse)
def get_overall_metrics():
    """
    Return overall model evaluation results loaded from backend/data/metrics.json.
    """
    try:
        return load_overall_metrics()
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load metrics: {e}")

@router.get("/user/{user_id}", response_model=UserStatsResponse)
def get_user_stats(user_id: int):
    """
    Get user profile stats including taste vector (affinity scores for 8 primary genres).
    """
    uid = int(user_id)
    
    # 1. Fetch user doc
    user_doc = users_col.find_one({"user_id": uid})
    if not user_doc:
        # Check if they exist in ratings at all
        if ratings_col.count_documents({"user_id": uid}) == 0:
            raise HTTPException(status_code=404, detail=f"User ID {uid} not found in database.")
        else:
            # Construct a default doc if ratings exist but user doc wasn't generated
            user_doc = {
                "user_id": uid,
                "avg_rating": 3.5,
                "genre_affinity": {}
            }

    # 2. Count ratings for the user
    n_rated = ratings_col.count_documents({"user_id": uid})
    
    # 3. Extract top genres (sorted by affinity score descending)
    genre_affinity = user_doc.get("genre_affinity", {})
    sorted_genres = sorted(genre_affinity.items(), key=lambda x: x[1], reverse=True)
    top_genres = [g[0] for g in sorted_genres[:5]] # Top 5 genres
    
    # 4. Construct taste vector for Action, Comedy, Drama, Thriller, Romance, Sci-Fi, Horror, Animation
    target_genres = ["Action", "Comedy", "Drama", "Thriller", "Romance", "Sci-Fi", "Horror", "Animation"]
    taste_vector = []
    for tg in target_genres:
        # Use user affinity, or try lowercase/case-insensitive match if not found directly
        score = genre_affinity.get(tg, 0.0)
        if score == 0.0:
            # Fallback check for case differences
            score = next((val for key, val in genre_affinity.items() if key.lower() == tg.lower()), 0.0)
        taste_vector.append(float(score))
        
    return {
        "avg_rating": float(user_doc.get("avg_rating", 0.0)),
        "n_rated": int(n_rated),
        "top_genres": top_genres,
        "taste_vector": taste_vector
    }
