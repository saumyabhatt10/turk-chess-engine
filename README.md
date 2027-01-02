# Turk: Chess Engine and Elo Predictor

A chess engine written in Python and a model that estimates a player's rating
from one game, served through a FastAPI and React web app.

## Results
- Elo prediction: mean absolute error of 278 points (mean baseline: 526), R² 0.67
- Engine: a shared transposition table searched 57% fewer nodes at depth 6

## Run
Needs Python, Node.js and Stockfish (put it in `stockfish/`).

    pip install chess fastapi uvicorn numpy pandas scikit-learn xgboost joblib zstandard
    python website.py
