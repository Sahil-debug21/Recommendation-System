# 🎬 CineMatch

CineMatch is a movie discovery project that combines a local TF-IDF
recommendation model with live movie information from TMDB.

The Streamlit app lets users search for a movie, browse popular and genre-based
lists, view movie details, and see similar titles. A FastAPI backend provides
the same search and recommendation features as reusable API endpoints.

## ✨ Features

- Search for movies by title
- Browse popular movies
- Filter movies by genre
- View posters, backdrops, ratings, runtimes, and descriptions
- Get content-based recommendations using TF-IDF cosine similarity
- Use the FastAPI documentation for direct API access
- Cache repeated TMDB and recommendation requests
- Display helpful in-app messages when TMDB or the local model is unavailable

## 🧠 How recommendations work

The project uses a preprocessed movie dataset stored in `data.pkl`. Each
movie has text features in the `tags` column, including description, genres,
tagline, and other processed information.

The saved TF-IDF matrix compares movies by cosine similarity. When a title is
selected, its similarity row is sorted and the closest catalog entries are
returned as recommendations.

The TMDB API is used to add poster images, backdrops, ratings, genres, and
movie descriptions that are more useful for the user interface.

## 📁 Project structure

```text
.
|-- app.py          Streamlit web application
|-- main.py         FastAPI backend and recommender logic
|-- requirements.txt
|-- Movies.csv      Original TMDB movie dataset
|-- data.pkl        Processed movie catalog
|-- indices.pkl     Title-to-row index mapping
|-- tf.pkl          Saved TF-IDF vectorizer
|-- tf_matrix       Saved TF-IDF sparse matrix
|-- .env            Local TMDB API key
|-- venv/           Python virtual environment
```

The saved model files are already included. `Movies.csv` is the source dataset,
but it is not required for the app to generate recommendations after the
`.pkl` and `tf_matrix` artifacts have been created.

## 🔧 Requirements

- Python 3.10 or newer
- A TMDB API key
- Internet access for TMDB data

The project dependencies are listed in `requirements.txt`:

- FastAPI
- Uvicorn
- Streamlit
- pandas
- NumPy
- SciPy
- scikit-learn
- HTTPX
- python-dotenv

## 🚀 Setup

### 1. Create a virtual environment

```powershell
python -m venv venv
```

### 2. Activate it

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure TMDB

Create a `.env` file in the project folder:

```env
TMDB_API_KEY=your_tmdb_api_key
```

Keep `.env` private and do not commit it to a public repository.

## ▶️ Run the Streamlit app

In a terminal, activate the environment and run:

```powershell
python -m streamlit run app.py
```

The app will usually open at:

```text
http://localhost:8501
```

## ⚙️ Run the FastAPI server

Open a second terminal, activate the same environment, and run:

```powershell
python -m uvicorn main:app --reload
```

The API will be available at:

- API: `http://127.0.0.1:8000`
- Interactive documentation: `http://127.0.0.1:8000/docs`
- Alternative documentation: `http://127.0.0.1:8000/redoc`

## 🌐 API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Checks whether recommender data is loaded |
| `GET` | `/search?q=Toy%20Story&limit=10` | Searches TMDB and returns a combined result |
| `GET` | `/recommend?title=Toy%20Story&limit=10` | Returns TF-IDF recommendations by query parameter |
| `GET` | `/recommend/{title}?limit=10` | Returns TF-IDF recommendations by URL path |
| `GET` | `/movie/{tmdb_id}` | Returns detailed information for a TMDB movie |
| `GET` | `/genre/{genre_name}?limit=10` | Returns popular movies in a named genre |

Example request:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/recommend?title=Toy%20Story&limit=5"
```

## 🖥️ Using the web app

1. Open the Streamlit application.
2. Enter a movie title and submit the search form.
3. Review the selected movie's poster, description, runtime, genre, and rating.
4. Scroll to **You might also like** for similar movies.
5. Use the sidebar to switch between popular movies and genre lists.
6. Select **View movie** on any card to open its details.

## 🔗 Streamlit and FastAPI

The Streamlit app can use the shared Python functions in `main.py` directly.
It does not need to use the FastAPI server for normal operation.

The FastAPI server is useful for testing, Swagger-based API exploration,
frontend integration, or clients that need JSON response data.

## ⚡ Caching

The Streamlit app caches:

- TMDB responses
- Genre lists
- Search results
- Movie details
- Genre discovery lists
- TF-IDF recommendation results
- Loaded recommender data

This reduces repeated API calls and keeps local model data in memory.

## 🛡️ Error handling

The app shows an in-page message when:

- TMDB cannot be reached
- A search has no result
- A genre list cannot be loaded
- Movie details cannot be retrieved
- A local title is missing from the recommender catalog

TMDB HTTP requests and network failures are also translated into clear
FastAPI error responses in `main.py`.

## 📝 Notes

- The TF-IDF matrix is stored in `tf_matrix`, not `tf_matrix.pkl`.
- `main.py` includes a fallback for `tf_matrix.pkl` if present.
- The saved scikit-learn objects may display a version warning if they were
  trained with an older scikit-learn release. The recommendations remain
  usable with the current environment.
- The virtual environment folder and `.env` file should not be committed to a
  public repository.

## 🧩 Troubleshooting

### `API KEY IS MISSING`

Make sure `.env` exists in the project folder and contains:

```env
TMDB_API_KEY=your_tmdb_api_key
```

### `TMDB is temporarily unavailable`

Check the internet connection and verify that the TMDB API key is valid.

### TF-IDF matrix not found

Confirm that `tf_matrix` exists in the project directory. A file named
`tf_matrix.pkl` is also supported as a fallback.

### Streamlit package is missing

Install dependencies with:

```powershell
python -m pip install -r requirements.txt
```

Then confirm that Streamlit is using the current environment:

```powershell
python -m streamlit run app.py
```

## 📊 Data and API

This project uses the included movie dataset and TMDB data for live posters,
backdrops, release details, and genres.

- Movie dataset: `Movies.csv`
- Live data provider: [The Movie Database (TMDB)](https://www.themoviedb.org/)

## 📄 License

No license is currently specified for this project.
