from pydantic import BaseModel
from typing import List, Optional


class WarmRecommendRequest(BaseModel):
    user_id: str
    top_k: Optional[int] = 10


class ColdStartRequest(BaseModel):
    parent_asin: str
    top_k: Optional[int] = 5


class RecommendedItem(BaseModel):
    rank: int
    parent_asin: str
    title: str
    score: Optional[float] = None


class RecommendResponse(BaseModel):
    query: str
    recommendations: List[RecommendedItem]
    model: str
