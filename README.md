# MatrixFlow — Hybrid Movie Recommendation System

A factorization-driven recommendation engine combining **Collaborative Filtering (SVD)**, **CTR Prediction (Logistic Regression)**, and **Hybrid Scoring** — trained on the MovieLens 25M dataset.

- **Live Demo:** https://matrixflow-three.vercel.app
- **Backend API:** https://matrixflow-backend.onrender.com/api/health
- **Dataset:** MovieLens 25M (25 million ratings, 162,000 users, 62,000 movies)

## How It Works

MatrixFlow uses a three-stage ML pipeline:

1. **Stage 1 — Collaborative Filtering (SVD)**
   Matrix factorisation using Singular Value Decomposition with `k=50` latent factors. Decomposes the `55,057 × 10,262` user-item rating matrix into `U`, `Σ`, and `Vt` to predict ratings and generate 100 candidate movies per user on the fly.
2. **Stage 2 — CTR Prediction (Logistic Regression)**
   A logistic regression model trained on 4 behavioural features (`avg_rating`, `rating_count`, `avg_movie_rating`, `movie_rating_count`) to predict click probability for each candidate.
3. **Stage 3 — Hybrid Scoring**
   Final ranking using the formula:
   `hybrid_score = 0.7 × CF_score + 0.3 × CTR_probability`

## Model Performance

| Model | Precision@10 | NDCG@10 |
| --- | --- | --- |
| Collaborative Filtering | 0.30 | 0.4250 |
| CTR Prediction | 0.30 | 0.7737 |
| Hybrid | 0.30 | 0.5391 |

- **CTR Model:** AUC-ROC = `0.846`, Log Loss = `0.483`
- Evaluation metrics are loaded dynamically from [`backend/data/metrics.json`](backend/data/metrics.json) (overridable via `METRICS_PATH`).

## Tech Stack

- **ML & Data:** Python, NumPy, SciPy, scikit-learn, MovieLens 25M, Jupyter (13 notebooks)
- **Backend:** FastAPI, Uvicorn, MongoDB Atlas, TMDB API (HTTPS)
- **Frontend:** React 19, Vite 8, Tailwind CSS, Framer Motion, Recharts, Lucide React
- **Deployment:** Backend on Render (`python-3.11.0`), Frontend on Vercel, Database on MongoDB Atlas

## Features

- Movie taste quiz on first login — matches you to similar users via cosine similarity on SVD latent factors
- Preference-based onboarding (age group, genre preferences, content type)
- Recommendation grid with CF, CTR, and Hybrid score breakdowns
- "Why Recommended?" popup with cast, overview, genre tags, and OTT availability (India)
- Watchlist and Profile page (`/profile`) with genre affinity radar chart
- Model comparison toggle (CF Only, CTR Only, Hybrid)
- Metrics dashboard backed by `backend/data/metrics.json`

## Project Structure

```text
MatrixFlow/
├── notebooks/              # 13 Jupyter notebooks (EDA → Model Comparison)
├── backend/                # FastAPI backend
│   ├── data/metrics.json   # Evaluation metrics served by /api/metrics
│   ├── routes/             # API endpoints (auth, recommend, metrics)
│   ├── services/           # Model loading and on-the-fly prediction
│   ├── tests/              # Automated backend smoke tests
│   └── utils/              # DB connection, JWT auth, seeding scripts
├── frontend/               # React + Vite frontend
│   └── src/
│       ├── components/     # SearchBar, MovieDetailModal, ProtectedRoute, Spinner
│       ├── context/        # AuthContext
│       └── pages/          # Home, Recommend, Watchlist, Profile, Metrics, About
├── *.pkl                   # Trained model files (default MODEL_PATH)
├── requirements.txt        # Research / Jupyter notebook environment
└── backend/requirements.txt # Pinned Render deployment dependencies (Python 3.11)
```

> **Note on `requirements.txt`:** The root [`requirements.txt`](requirements.txt) captures the full local Jupyter/research environment (newer NumPy/SciPy/scikit-learn), while [`backend/requirements.txt`](backend/requirements.txt) pins the exact versions required to run the FastAPI API on Render with Python 3.11 (`numpy==1.26.4`, `scipy==1.13.0`, `scikit-learn==1.4.0`).

## Running Locally

### Backend

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
# Edit .env: set MONGO_URI, TMDB_API_KEY, and SECRET_KEY
# MODEL_PATH defaults to the repo root (..) where *.pkl files live
python -m uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Set `VITE_API_URL` in `frontend/.env` if your backend is not running at `http://localhost:8000`.

### Running Tests

```bash
cd backend
python -m unittest discover -s tests -v
```

```bash
cd frontend
npm run lint
npm run build
```

## Known Limitations

- Dataset covers movies up to 2019 — newer releases are not in the training data
- MovieLens 25M is predominantly Western cinema — limited regional and Indian movie representation
- Cold start is handled via popularity-based fallback and preference quiz

## Academic Context

Built as a research project under the supervision of Prof. Sandeep Verma at SRM University AP, Department of Mathematics.

MatrixFlow © 2026
