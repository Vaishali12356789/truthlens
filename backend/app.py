from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from engine import analyze_news

app = FastAPI(title="TruthLens API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class NewsRequest(BaseModel):
    headline: str
    source_verified: bool = False
    forward_count: int = 1

@app.post("/analyze")
def analyze_endpoint(req: NewsRequest):
    return analyze_news(
        headline=req.headline,
        source_verified=req.source_verified,
        forward_count=req.forward_count,
    )