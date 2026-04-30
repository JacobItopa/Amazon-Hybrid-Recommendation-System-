import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import MagicMock, patch
import sys
import os

# Ensure src is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/api')))

# Mock the engine before importing the app
mock_engine = MagicMock()
mock_engine.predict_warm.return_value = [
    {"rank": 1, "parent_asin": "ITEM_0001", "title": "Test Product 1"},
    {"rank": 2, "parent_asin": "ITEM_0002", "title": "Test Product 2"}
]
mock_engine.predict_cold.return_value = [
    {"rank": 1, "parent_asin": "ITEM_0003", "title": "Test Product 3", "score": 0.95},
]

@pytest.mark.asyncio
async def test_health_endpoint():
    # Patch the engine import in main.py
    with patch("main.engine", mock_engine):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            response = await ac.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

@pytest.mark.asyncio
async def test_recommend_warm_endpoint():
    with patch("main.engine", mock_engine):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            response = await ac.post("/recommend/warm", json={"user_id": "USER_001", "top_k": 2})
        
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "USER_001"
        assert len(data["recommendations"]) == 2
        assert data["model"] == "SASRec"

@pytest.mark.asyncio
async def test_recommend_cold_endpoint():
    with patch("main.engine", mock_engine):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            response = await ac.post("/recommend/cold", json={"parent_asin": "ITEM_NEW", "top_k": 1})
        
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "ITEM_NEW"
        assert len(data["recommendations"]) == 1
        assert "score" in data["recommendations"][0]
