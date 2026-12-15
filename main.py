import os
import pickle
from typing import Optional, List, Dict, Any

# Data science dependencies provide the saved movie catalog and cosine matching.
import numpy as np
import pandas as pd
import httpx

# FastAPI dependencies define the API application, middleware, and responses.
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# Read the TMDB credential from the local environment and fail clearly if absent.
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"
TMDB_IMG_ORIGINAL = "https://image.tmdb.org/t/p/original"

if not TMDB_API_KEY:
    raise RuntimeError("API KEY IS MISSING")

# Create the FastAPI application and allow browser clients to call it.
app = FastAPI(title="Movie Recommender System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Point to the saved movie catalog, title index, vectorizer, and similarity matrix.
DF_PATH = os.path.join(BASE_DIR, "data.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tf_matrix")
TFIDF_PATH = os.path.join(BASE_DIR, "tf.pkl")

df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
tfidf_obj: Any = None

TITLE_TO_IDX: Optional[Dict[str, int]] = None


# Pydantic response model for a compact TMDB movie card.
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


# Pydantic response model for the full selected-movie detail view.
class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = Field(default_factory=list)


# Pydantic response model for one TF-IDF recommendation and optional TMDB card.
class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


# Pydantic response model for the combined search, recommendation, and genre bundle.
class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


def _norm_title(t: str) -> str:
    # Normalize a title to make catalog and TMDB title matching case-insensitive.
    return str(t).strip().lower()


def make_img_url(path: Optional[str]) -> Optional[str]:
    # Convert a TMDB poster path into a complete image URL.
    if not path:
        return None

    return f"{TMDB_IMG_500}{path}"

async def tmdb_get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    # Call TMDB with the API key and convert network or HTTP failures into API errors.
    q = dict(params)
    q["api_key"] = TMDB_API_KEY

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(
                f"{TMDB_BASE}{path}",
                params=q
            )

    except httpx.RequestError as e:
        raise HTTPException(
            status_code=502,
            detail=f"TMDB request error: {type(e).__name__} | {repr(e)}",
        )

    if r.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"TMDB error {r.status_code}: {r.text}"
        )

    return r.json()  


def _load_pickle(path: str) -> Any:
    # Safely load one serialized recommender artifact from disk.
    with open(path, "rb") as file:
        return pickle.load(file)


@app.on_event("startup")
def load_recommender_data() -> None:
    # Load all saved artifacts once when the API process starts.
    global df, indices_obj, tfidf_matrix, tfidf_obj, TITLE_TO_IDX

    df = _load_pickle(DF_PATH)
    indices_obj = _load_pickle(INDICES_PATH)
    tfidf_obj = _load_pickle(TFIDF_PATH)

    matrix_path = TFIDF_MATRIX_PATH
    if not os.path.exists(matrix_path):
        fallback_path = os.path.join(BASE_DIR, "tf_matrix.pkl")
        if not os.path.exists(fallback_path):
            raise RuntimeError("TF-IDF matrix file is missing")
        matrix_path = fallback_path
    tfidf_matrix = _load_pickle(matrix_path)

    title_to_idx: Dict[str, int] = {}

    if isinstance(indices_obj, dict):
        title_to_idx = {
            _norm_title(title): int(index)
            for title, index in indices_obj.items()
        }
    elif isinstance(indices_obj, pd.Series):
        title_to_idx = {
            _norm_title(title): int(index)
            for title, index in indices_obj.items()
        }
    elif isinstance(indices_obj, pd.DataFrame):
        title_column = "title" if "title" in indices_obj.columns else indices_obj.columns[0]
        title_to_idx = {
            _norm_title(row[title_column]): int(row.name)
            for _, row in indices_obj.iterrows()
        }

    if df is not None and not title_to_idx:
        title_to_idx = {
            _norm_title(title): int(index)
            for index, title in enumerate(df["title"].tolist())
        }

    TITLE_TO_IDX = title_to_idx


def _find_local_index(title: str) -> Optional[int]:
    # Find an exact normalized title first, then allow a small partial-title match.
    if TITLE_TO_IDX is None:
        return None

    normalized = _norm_title(title)
    index = TITLE_TO_IDX.get(normalized)
    if index is not None:
        return index

    for known_title, known_index in TITLE_TO_IDX.items():
        if normalized in known_title or known_title in normalized:
            return known_index
    return None


def _movie_card(movie: Dict[str, Any]) -> TMDBMovieCard:
    # Convert a raw TMDB search result into the project card response shape.
    return TMDBMovieCard(
        tmdb_id=int(movie["id"]),
        title=str(movie.get("title") or movie.get("name") or ""),
        poster_url=make_img_url(movie.get("poster_path")),
        release_date=movie.get("release_date"),
        vote_average=movie.get("vote_average"),
    )


def _movie_details(movie: Dict[str, Any]) -> TMDBMovieDetails:
    # Convert raw TMDB movie details into the project detail response shape.
    return TMDBMovieDetails(
        tmdb_id=int(movie["id"]),
        title=str(movie.get("title") or movie.get("name") or ""),
        overview=movie.get("overview"),
        release_date=movie.get("release_date"),
        poster_url=make_img_url(movie.get("poster_path")),
        backdrop_url=(
            f"{TMDB_IMG_ORIGINAL}{movie['backdrop_path']}"
            if movie.get("backdrop_path")
            else None
        ),
        genres=movie.get("genres") or [],
    )


def _tfidf_recommendations(title: str, limit: int) -> List[TFIDFRecItem]:
    # Rank catalog rows by cosine similarity to the selected movie title.
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=503, detail="Recommender data is not loaded")

    index = _find_local_index(title)
    if index is None:
        raise HTTPException(status_code=404, detail=f"Movie '{title}' was not found")

    if index < 0 or index >= tfidf_matrix.shape[0]:
        raise HTTPException(status_code=404, detail="Movie index is out of range")

    from sklearn.metrics.pairwise import cosine_similarity

    similarities = cosine_similarity(
        tfidf_matrix[index],
        tfidf_matrix,
    ).ravel()

    candidate_indices = np.argsort(-similarities)
    recommendations: List[TFIDFRecItem] = []

    for candidate_index in candidate_indices:
        candidate_index = int(candidate_index)
        if candidate_index == index:
            continue

        candidate_title = str(df.iloc[candidate_index]["title"])
        recommendations.append(
            TFIDFRecItem(
                title=candidate_title,
                score=float(similarities[candidate_index]),
            )
        )
        if len(recommendations) >= limit:
            break

    return recommendations


async def _attach_tmdb_cards(items: List[TFIDFRecItem]) -> None:
    # Add poster and release metadata to each local TF-IDF recommendation.
    for item in items:
        try:
            result = await tmdb_get(
                "/search/movie",
                {"query": item.title, "include_adult": "false", "page": 1},
            )
            movies = result.get("results") or []
            if movies:
                item.tmdb = _movie_card(movies[0])
        except HTTPException:
            item.tmdb = None


@app.get("/health")
def health() -> Dict[str, bool]:
    # Report whether the catalog and TF-IDF matrix were loaded successfully.
    return {"ok": df is not None and tfidf_matrix is not None}


@app.get("/", include_in_schema=False)
def root() -> Dict[str, str]:
    # Return a small API discovery message for the root URL.
    return {"message": "Movie Recommender API", "docs": "/docs"}


@app.get("/recommend")
async def recommend(
    title: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
) -> List[TFIDFRecItem]:
    # Recommend similar movies through a query parameter.
    recommendations = _tfidf_recommendations(title, limit)
    await _attach_tmdb_cards(recommendations)
    return recommendations


@app.get("/recommend/{title}")
async def recommend_by_path(
    title: str,
    limit: int = Query(10, ge=1, le=50),
) -> List[TFIDFRecItem]:
    # Recommend similar movies through a URL path parameter.
    recommendations = _tfidf_recommendations(title, limit)
    await _attach_tmdb_cards(recommendations)
    return recommendations


@app.get("/movie/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details(tmdb_id: int) -> TMDBMovieDetails:
    # Return detailed TMDB information for one numeric movie ID.
    result = await tmdb_get(f"/movie/{tmdb_id}", {})
    return _movie_details(result)


@app.get("/genre/{genre_name}", response_model=List[TMDBMovieCard])
async def genre_recommendations(
    genre_name: str,
    limit: int = Query(10, ge=1, le=50),
) -> List[TMDBMovieCard]:
    # Resolve a genre name to TMDB ID and return popular movies in that genre.
    genres = await tmdb_get("/genre/movie/list", {})
    genre_id = next(
        (
            genre["id"]
            for genre in genres.get("genres", [])
            if _norm_title(genre["name"]) == _norm_title(genre_name)
        ),
        None,
    )
    if genre_id is None:
        raise HTTPException(status_code=404, detail=f"Genre '{genre_name}' was not found")

    result = await tmdb_get(
        "/discover/movie",
        {
            "with_genres": genre_id,
            "sort_by": "popularity.desc",
            "include_adult": "false",
        },
    )
    return [_movie_card(movie) for movie in (result.get("results") or [])[:limit]]


@app.get("/search", response_model=SearchBundleResponse)
async def search(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
) -> SearchBundleResponse:
    # Combine TMDB search details, TF-IDF matches, and genre matches in one response.
    search_result = await tmdb_get(
        "/search/movie",
        {"query": q, "include_adult": "false", "page": 1},
    )
    movies = search_result.get("results") or []
    if not movies:
        raise HTTPException(status_code=404, detail=f"Movie '{q}' was not found")

    selected = movies[0]
    details = await tmdb_get(f"/movie/{selected['id']}", {})
    movie_details = _movie_details(details)

    local_title = str(selected.get("title") or q)
    try:
        tfidf_recommendations = _tfidf_recommendations(local_title, limit)
    except HTTPException as error:
        if error.status_code == 404:
            tfidf_recommendations = []
        else:
            raise
    await _attach_tmdb_cards(tfidf_recommendations)

    genre_recommendations: List[TMDBMovieCard] = []
    if details.get("genres"):
        genre_id = details["genres"][0]["id"]
        genre_result = await tmdb_get(
            "/discover/movie",
            {
                "with_genres": genre_id,
                "sort_by": "popularity.desc",
                "include_adult": "false",
            },
        )
        genre_recommendations = [
            _movie_card(movie)
            for movie in (genre_result.get("results") or [])[:limit]
        ]

    return SearchBundleResponse(
        query=q,
        movie_details=movie_details,
        tfidf_recommendations=tfidf_recommendations,
        genre_recommendations=genre_recommendations,
    )


