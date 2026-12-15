from typing import Any, Dict, List

# HTTP client and Streamlit provide API access and the interactive web UI.
import httpx
import streamlit as st

# Import the shared recommender, TMDB configuration, and artifact-loading code.
import main


# Configure the browser title, icon, and full-width Streamlit layout.
st.set_page_config(
    page_title="CineMatch - Movie Recommender",
    page_icon=":material/movie:",
    layout="wide",
)


@st.cache_resource
def load_recommender() -> None:
    # Load the shared TF-IDF model once per Streamlit process.
    main.load_recommender_data()


@st.cache_data(ttl=900)
def tmdb_get(path: str, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
    # Send one TMDB request, retry a temporary failure once, and return JSON.
    query = dict(params or {})
    query["api_key"] = main.TMDB_API_KEY

    last_error: httpx.HTTPError | None = None
    for _ in range(2):
        try:
            response = httpx.get(
                f"{main.TMDB_BASE}{path}",
                params=query,
                timeout=20,
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as error:
            last_error = error

    raise RuntimeError("TMDB is temporarily unavailable") from last_error


@st.cache_data(ttl=3600)
def search_movies(query: str) -> List[Dict[str, Any]]:
    # Search TMDB for a user-provided title and return the first eight matches.
    if not query.strip():
        return []

    data = tmdb_get(
        "/search/movie",
        {
            "query": query.strip(),
            "include_adult": "false",
            "page": 1,
        },
    )
    return data.get("results", [])[:8]


@st.cache_data(ttl=3600)
def get_movie_details(tmdb_id: int) -> Dict[str, Any]:
    # Fetch the overview, poster, backdrop, runtime, and genres for one movie.
    return tmdb_get(f"/movie/{tmdb_id}", {})


@st.cache_data(ttl=900)
def get_discover_movies(genre_id: int) -> List[Dict[str, Any]]:
    # Get a small list of popular movies for a selected TMDB genre.
    data = tmdb_get(
        "/discover/movie",
        {
            "with_genres": genre_id,
            "sort_by": "popularity.desc",
            "include_adult": "false",
            "page": 1,
        },
    )
    return data.get("results", [])[:12]


@st.cache_data(ttl=3600)
def get_genres() -> List[Dict[str, Any]]:
    # Fetch the TMDB genre list for the sidebar filter.
    data = tmdb_get("/genre/movie/list", {})
    return data.get("genres", [])


@st.cache_data(ttl=900)
def get_recommendations(title: str, limit: int) -> List[Dict[str, Any]]:
    # Convert local TF-IDF matches into cards enriched with TMDB metadata.
    items = main._tfidf_recommendations(title, limit)
    recommendations: List[Dict[str, Any]] = []

    for item in items:
        tmdb_movie = item.tmdb
        if tmdb_movie is None:
            try:
                search_result = tmdb_get(
                    "/search/movie",
                    {
                        "query": item.title,
                        "include_adult": "false",
                        "page": 1,
                    },
                )
                matches = search_result.get("results", [])
                tmdb_movie = main._movie_card(matches[0]) if matches else None
            except httpx.HTTPError:
                tmdb_movie = None

        recommendations.append(
            {
                "title": item.title,
                "score": item.score,
                "tmdb": tmdb_movie.model_dump() if tmdb_movie else None,
            }
        )

    return recommendations


def poster_url(path: str | None) -> str | None:
    # Build a TMDB poster URL from an optional poster path.
    return f"{main.TMDB_IMG_500}{path}" if path else None


def backdrop_url(path: str | None) -> str | None:
    # Build a full-size TMDB backdrop URL from an optional backdrop path.
    return f"{main.TMDB_IMG_ORIGINAL}{path}" if path else None


def rating_label(value: float | None) -> str:
    # Format a TMDB rating consistently, or show an unavailable rating.
    if value is None:
        return "Not rated"
    return f"{value:.1f}/10"


def render_movie_card(movie: Dict[str, Any], key_prefix: str) -> None:
    # Render one accessible, bordered movie card and open its details on click.
    poster = poster_url(movie.get("poster_path"))
    title = movie.get("title") or movie.get("name") or "Untitled"
    release_date = movie.get("release_date") or "Release date unavailable"
    vote_average = movie.get("vote_average")

    with st.container(border=True, height="stretch"):
        if poster:
            st.image(
                poster,
                alt=f"Poster for {title}",
                width="stretch",
            )
        else:
            st.container(height=220, border=True)
            st.caption("Poster unavailable")

        st.subheader(title)
        st.caption(release_date)

        if vote_average is not None:
            st.badge(rating_label(float(vote_average)), icon=":material/star:", color="yellow")

        if st.button(
            "View movie",
            key=f"{key_prefix}_{movie.get('id')}",
            width="stretch",
        ):
            st.session_state.selected_tmdb_id = int(movie["id"])
            st.session_state.selected_title = title
            st.rerun()


load_recommender()

# Display the page title and a short explanation above the controls.
st.title("CineMatch", icon=":material/movie:")
st.caption("Discover films with TMDB data and a local TF-IDF recommender")

# Keep the selected movie and search text stable across Streamlit reruns.
st.session_state.setdefault("selected_tmdb_id", None)
st.session_state.setdefault("selected_title", "")

# Render genre choices in the sidebar and degrade gracefully during an API outage.
with st.sidebar:
    st.header("Explore", icon=":material/explore:")

    try:
        genres = get_genres()
    except Exception:
        genres = []
        st.warning("Genre list is temporarily unavailable.")
    genre_names = [genre["name"] for genre in genres]
    selected_genre = st.selectbox(
        "Browse by genre",
        ["Popular"] + genre_names,
        index=0,
    )

    st.caption("Search for a title or choose a popular genre.")

# Batch the search input and submit button inside a borderless form.
with st.form("movie_search", border=False):
    search_row = st.container(horizontal=True, vertical_alignment="bottom")
    with search_row:
        query = st.text_input(
            "Movie title",
            value=st.session_state.selected_title,
            placeholder="Try Interstellar, The Matrix, or Barbie",
            type="search",
            key="search_query",
        )
        submitted = st.form_submit_button(
            "Search",
            icon=":material/search:",
            type="primary",
        )

# Run search only after submission and update the selected movie state.
if submitted and query.strip():
    st.session_state.selected_title = query.strip()
    search_failed = False
    try:
        matches = search_movies(query.strip())
    except Exception:
        matches = []
        search_failed = True
        st.error("TMDB search is temporarily unavailable. Please try again.")

    if matches:
        st.session_state.selected_tmdb_id = int(matches[0]["id"])
        st.session_state.selected_title = str(matches[0]["title"])
    elif not search_failed:
        st.session_state.selected_tmdb_id = None
        st.error(f"No movies found for \"{query.strip()}\".")

selected_tmdb_id = st.session_state.selected_tmdb_id

# Show the selected movie's details and TF-IDF recommendations.
if selected_tmdb_id:
    try:
        details = get_movie_details(int(selected_tmdb_id))
        hero_poster = poster_url(details.get("poster_path"))
        hero_backdrop = backdrop_url(details.get("backdrop_path"))

        st.subheader(details.get("title") or st.session_state.selected_title)

        hero_left, hero_right = st.columns([1, 2.2], gap="large")

        with hero_left:
            if hero_poster:
                st.image(
                    hero_poster,
                    alt=f"Poster for {details.get('title')}",
                    width="stretch",
                )

        with hero_right:
            if hero_backdrop:
                st.image(
                    hero_backdrop,
                    alt=f"Backdrop from {details.get('title')}",
                    width="stretch",
                )

            st.caption(
                " | ".join(
                    [
                        str(details.get("release_date") or "Release date unavailable"),
                        str(details.get("runtime") or "--") + " min",
                        rating_label(details.get("vote_average")),
                    ]
                )
            )

            genre_names = [
                genre["name"] for genre in details.get("genres", [])
            ]
            if genre_names:
                st.caption("Genres: " + ", ".join(genre_names))

            st.write(details.get("overview") or "No overview is available.")

        st.header("You might also like", icon=":material/auto_awesome:")

        try:
            recommendations = get_recommendations(
                str(details.get("title") or st.session_state.selected_title),
                10,
            )
        except Exception as error:
            recommendations = []
            st.warning(f"TF-IDF recommendations unavailable: {error}")

        if recommendations:
            for start in range(0, len(recommendations), 5):
                columns = st.columns(5)
                for column, recommendation in zip(
                    columns,
                    recommendations[start:start + 5],
                ):
                    tmdb_movie = recommendation["tmdb"]
                    if not tmdb_movie:
                        continue

                    with column:
                        render_movie_card(
                            {
                                "id": tmdb_movie["tmdb_id"],
                                "title": tmdb_movie["title"],
                                "poster_path": (
                                    tmdb_movie["poster_url"].replace(main.TMDB_IMG_500, "")
                                    if tmdb_movie["poster_url"]
                                    else None
                                ),
                                "release_date": tmdb_movie["release_date"],
                                "vote_average": tmdb_movie["vote_average"],
                            },
                            f"recommendation_{start}",
                        )
        # Show popular or genre-filtered cards when no movie is selected.
        else:
            st.caption("No recommendations found for this title.")
    except Exception as error:
        st.error(f"Could not load movie details: {error}")

else:
    st.header("Popular picks", icon=":material/trending_up:")

    if selected_genre != "Popular":
        genre_id = next(
            (
                genre["id"]
                for genre in genres
                if genre["name"] == selected_genre
            ),
            None,
        )
        try:
            popular_movies = get_discover_movies(genre_id) if genre_id else []
        except Exception:
            popular_movies = []
            st.error("Movies for this genre are temporarily unavailable.")
    else:
        try:
            popular_movies = tmdb_get(
                "/movie/popular",
                {"page": 1, "include_adult": "false"},
            ).get("results", [])[:12]
        except Exception:
            popular_movies = []
            st.error("Popular movies are temporarily unavailable.")

    if popular_movies:
        for start in range(0, len(popular_movies), 5):
            columns = st.columns(5)
            for column, movie in zip(
                columns,
                popular_movies[start:start + 5],
            ):
                with column:
                    render_movie_card(
                        movie,
                        f"popular_{start}_{movie.get('id')}",
                    )
    else:
        st.caption("No popular movies are available right now.")
