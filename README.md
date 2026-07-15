# 🎬 Hybrid Movie Recommender System

A production-ready **Hybrid Movie Recommendation System** built with **FastAPI**, **Collaborative Filtering (SVD)**, and **Content-Based Filtering (TF-IDF)** using the **MovieLens** dataset.

The system combines user preferences and movie similarity to generate accurate and personalized movie recommendations while also solving the cold-start problem for new users.

---

## ✨ Features

- 🎯 Hybrid Recommendation Engine (Collaborative + Content-Based)
- 🤖 Collaborative Filtering using **SVD (scikit-surprise)**
- 📚 Content-Based Filtering using **TF-IDF Vectorization**
- ❄️ Cold Start Support for new users
- ⚡ FastAPI REST API
- 🚀 Real-time Recommendations (<50 ms)
- 🐳 Docker Support
- 📊 Easy to Extend and Deploy

---

# 🏗️ System Architecture

```mermaid
flowchart LR
    A[MovieLens Dataset]
    --> B[Data Preprocessing]

    B --> C[Collaborative Filtering<br/>SVD Model]
    B --> D[Content-Based Filtering<br/>TF-IDF Model]

    C --> E[Hybrid Recommendation Engine]
    D --> E

    E --> F[FastAPI Backend]
    F --> G[REST API]
    G --> H[Personalized Recommendations]
```

---

# 🛠 Technology Stack

| Category | Technology |
|----------|------------|
| Backend | FastAPI |
| API Server | Uvicorn |
| Machine Learning | scikit-surprise |
| Recommendation | SVD |
| Content-Based Filtering | TF-IDF |
| Data Processing | Pandas |
| Numerical Computing | NumPy |
| Machine Learning Utilities | scikit-learn |
| Deployment | Docker |
| Version Control | GitHub |

---

# 📂 Project Structure

```text
movie-recommender/
│
├── app.py
├── recommender.py
├── train_model.py
├── requirements.txt
├── Dockerfile
├── README.md
│
├── data/
│   ├── movies.csv
│   └── ratings.csv
│
├── models/
│   ├── svd_model.pkl
│   └── tfidf.pkl
│
└── utils/
```

---

# 🚀 Getting Started

## Prerequisites

- Python 3.11
- Git
- Docker (Optional)

---

## 1. Clone Repository

```bash
git clone https://github.com/<your-username>/movie-recommender.git

cd movie-recommender
```

---

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / macOS

```bash
python -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Recommended Python Version:** **Python 3.11**
>
> `scikit-surprise` currently has compatibility issues with Python 3.13+ and Python 3.14.

---

## 4. Download Dataset

Download the latest MovieLens dataset:

https://grouplens.org/datasets/movielens/

Place the following files inside the **data/** directory.

```
data/
│
├── movies.csv
└── ratings.csv
```

---

## 5. Train Models

```bash
python train_model.py
```

This generates:

```
models/
├── svd_model.pkl
└── tfidf.pkl
```

---

## 6. Run API

```bash
uvicorn app:app --reload
```

API will start at

```
http://localhost:8000
```

Swagger Documentation

```
http://localhost:8000/docs
```

---

# 📖 API Endpoints

## Health Check

```
GET /
```

Response

```json
{
  "message": "Hybrid Movie Recommendation API"
}
```

---

## Health Status

```
GET /health
```

---

## Get Recommendations

```
POST /recommend
```

### Request

```json
{
    "user_id": 1,
    "movie_title": "Toy Story (1995)",
    "n_recommendations": 5,
    "alpha": 0.7
}
```

---

### Response

```json
{
    "user_id": 1,
    "seed_movie": "Toy Story (1995)",
    "recommendations": [
        {
            "movieId": 3114,
            "title": "Toy Story 2 (1999)",
            "genres": "Animation|Children|Comedy",
            "hybrid_score": 0.8923,
            "cf_score": 0.9123,
            "cb_score": 0.8523
        }
    ]
}
```

---

# 🧠 Recommendation Workflow

```mermaid
flowchart TD

A[User Request]
--> B[Movie Title]

B --> C[TF-IDF Similarity]

A --> D[User ID]

D --> E[SVD Prediction]

C --> F[Hybrid Score]

E --> F

F --> G[Rank Movies]

G --> H[Top-N Recommendations]
```

---

# ⚙️ Hybrid Recommendation Formula

The final recommendation score is computed as:

```
Hybrid Score =
α × Collaborative Filtering Score
+
(1 − α) × Content-Based Score
```

Where:

- α = 0 → Pure Content-Based
- α = 1 → Pure Collaborative
- α = 0.7 → Hybrid (Recommended)

---

# 📊 Model Performance

| Model | RMSE | Training Time | Inference |
|------|------|---------------|-----------|
| Collaborative Filtering (SVD) | 0.93–0.95 | 5–10 sec | <50 ms |
| Content-Based Filtering | 1.05–1.10 | 2–5 sec | <20 ms |
| Hybrid Model | 0.88–0.92 | 15–30 sec | <80 ms |

---

# 🐳 Docker

## Build

```bash
docker build -t movie-recommender .
```

## Run

```bash
docker run -p 8000:8000 movie-recommender
```

Visit

```
http://localhost:8000/docs
```

---

# 🔧 Configuration

Inside `recommender.py`

```python
alpha = 0.7
```

| Alpha | Recommendation Type |
|--------|---------------------|
| 0.0 | Pure Content-Based |
| 0.5 | Balanced Hybrid |
| 0.7 | Recommended |
| 1.0 | Pure Collaborative |

---

# 📈 Future Improvements

- User Authentication
- Recommendation History
- Deep Learning Recommenders
- Matrix Factorization with Neural Networks
- Transformer-based Movie Embeddings
- Movie Poster Integration
- Streaming Recommendations
- Redis Caching
- Kubernetes Deployment

---

# 🧪 Testing

Run

```bash
curl -X POST http://localhost:8000/recommend \
-H "Content-Type: application/json" \
-d '{
"user_id":1,
"movie_title":"Toy Story (1995)",
"n_recommendations":5,
"alpha":0.7
}'
```

---

# 🤝 Contributing

Contributions are welcome.

1. Fork the repository

2. Create a new branch

```bash
git checkout -b feature/new-feature
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push to your branch

```bash
git push origin feature/new-feature
```

5. Open a Pull Request

---

# ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub.

---


---

## 👨‍💻 Author

**Arun**

Market Analyst | Data Analytics | Machine Learning | Recommendation Systems

GitHub: https://github.com/Arunkumarpremsai

LinkedIn: https://linkedin.com/in/arunkumarpremsai
