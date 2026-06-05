# ============================================================
# app.py — Movie Recommendation System
# Assisted by Claude (Anthropic), adapted by the group
# Run with: streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import gdown

# ── DOWNLOAD MODEL FILES FROM GOOGLE DRIVE ───────────────────
FILES = {
    "new_df.pkl":           "19dy7g0n3f80WuBM-sZlAEC7DG3CxOxcT",
    "similarity_tfidf.pkl": "1yOswd41oXi-YuogZZNyjQ20m0Tp8_oQK",
    "similarity_cv.pkl":    "1DWfd1-GafhxgY4fIQzJGPiMWHVXOD21E",
}

for filename, file_id in FILES.items():
    if not os.path.exists(filename):
        gdown.download(f"https://drive.google.com/uc?id={file_id}", filename, quiet=False)

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ── LOAD SAVED MODEL ─────────────────────────────────────────
@st.cache_data
def load_model():
    with open("new_df.pkl", "rb") as f:
        movies = pickle.load(f)
    with open("similarity_tfidf.pkl", "rb") as f:
        tfidf_similarity = pickle.load(f)
    with open("similarity_cv.pkl", "rb") as f:
        cv_similarity = pickle.load(f)
    return movies, tfidf_similarity, cv_similarity

try:
    movies, tfidf_similarity, cv_similarity = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── RECOMMEND FUNCTION ────────────────────────────────────────
def recommend(movie_title, similarity_matrix, num=10):
    matches = movies[movies["title"].str.lower() == movie_title.lower()]
    if matches.empty:
        return []
    idx    = matches.index[0]
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:num+1]
    return [(movies.iloc[i]["title"], round(float(score), 4))
            for i, score in scores]

# ── HEADER ────────────────────────────────────────────────────
st.title("🎬 Movie Recommendation System")
st.markdown("##### TechCrush AI/ML Bootcamp — Capstone Project")
st.divider()

if not model_loaded:
    st.error("Model files not found. Make sure all .pkl files are in the same folder as app.py")
    st.stop()

# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    model_choice = st.radio(
        "Choose Model:",
        ["TF-IDF (Recommended)", "CountVectorizer"],
        index=0
    )

    num_recs = st.slider(
        "Number of recommendations:",
        min_value=5,
        max_value=20,
        value=10
    )

    similarity_matrix = (
        tfidf_similarity
        if "TF-IDF" in model_choice
        else cv_similarity
    )

    st.divider()
    st.markdown("**About the models:**")
    st.markdown("""
- **TF-IDF** weights rare, distinctive words higher. Better for specific films.
- **CountVectorizer** uses raw word counts. Good for mainstream films.
    """)
    st.divider()
    st.caption(f"Total movies in database: {len(movies)}")

# ── TABS ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Recommendations", "📊 EDA Charts", "ℹ️ How It Works"])

# ════════════════════════
# TAB 1 — RECOMMENDATIONS
# ════════════════════════
with tab1:
    col1, col2 = st.columns([2, 1])

    with col1:
        movie_list     = sorted(movies["title"].dropna().unique())
        selected_movie = st.selectbox(
            "Select or type a movie title:",
            movie_list,
            index=movie_list.index("The Dark Knight")
                  if "The Dark Knight" in movie_list else 0
        )

        if st.button("Surprise Me - Pick a Random Movie"):
            import random
            selected_movie = random.choice(movie_list)
            st.info(f"We picked: **{selected_movie}** - now click Get Recommendations!")

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        get_button = st.button(
            "🎯 Get Recommendations",
            use_container_width=True,
            type="primary"
        )

    if get_button:
        with st.spinner("Finding similar movies..."):
            results = recommend(selected_movie, similarity_matrix, num_recs)

        if results:
            st.success(f"Top {num_recs} movies similar to **{selected_movie}**")
            st.divider()

            col_a, col_b = st.columns(2)
            for i, (title, score) in enumerate(results, 1):
                bar_width = int(score * 100)
                card = f"""
                <div style="
                    background-color:#1e1e2e;
                    border-radius:10px;
                    padding:12px 16px;
                    margin-bottom:10px;
                    border-left:4px solid #FF6B6B;
                ">
                    <b style="color:#ffffff;">#{i} {title}</b><br>
                    <small style="color:#aaaaaa;">Similarity: {score}</small><br>
                    <div style="
                        background:#FF6B6B;
                        height:6px;
                        width:{bar_width}%;
                        border-radius:3px;
                        margin-top:6px;
                    "></div>
                </div>
                """
                if i % 2 != 0:
                    col_a.markdown(card, unsafe_allow_html=True)
                else:
                    col_b.markdown(card, unsafe_allow_html=True)
        else:
            st.error("Movie not found. Try the search box below.")

    st.divider()
    with st.expander("🔍 Search for a movie by keyword"):
        query = st.text_input("Type part of a title:")
        if query:
            found = movies[movies["title"].str.lower().str.contains(
                query.lower()
            )]
            if not found.empty:
                for title in found["title"].head(10):
                    st.markdown(f"- {title}")
            else:
                st.warning("No matches found.")

# ════════════════════════
# TAB 2 — EDA CHARTS
# ════════════════════════
with tab2:
    st.subheader("📊 Exploratory Data Analysis")
    st.divider()

    charts = [
        ("chart1_genres.png",
         "Top 15 Most Common Genres",
         "Drama dominates the dataset. Genre is the strongest signal for similarity in our model."),

        ("chart2_keywords.png",
         "Top 15 Most Common Keywords",
         "Keywords capture stylistic traits that genres alone cannot — like 'independent film' or 'based on novel'."),

        ("chart3_overview_length.png",
         "Overview Word Count Distribution",
         "Most overviews are 20–60 words. Consistent length means overview text is a reliable feature across the dataset."),

        ("chart4_cast.png",
         "Most Frequently Appearing Actors",
         "Certain actors appear across hundreds of films. Cast is a strong signal for recommending similar movies."),

        ("chart5_genres_per_movie.png",
         "Number of Genres Per Movie",
         "Most movies have 2–4 genres, confirming our tags column carries rich multi-genre signals."),

        ("chart6_evaluation.png",
         "Precision@5 — CountVectorizer vs TF-IDF",
         "TF-IDF outperforms CountVectorizer overall. It was selected as our final model."),
    ]

    for filename, title, observation in charts:
        try:
            st.markdown(f"**{title}**")
            st.image(filename, use_column_width=True)
            st.info(f"📝 {observation}")
            st.divider()
        except:
            st.warning(f"{filename} not found. Make sure it is in the same folder as app.py.")

# ════════════════════════
# TAB 3 — HOW IT WORKS
# ════════════════════════
with tab3:
    st.subheader("ℹ️ How It Works")
    st.divider()
    st.markdown("""
### What type of system is this?
A **Content-Based Recommendation System** — it recommends movies
based on how similar their content is, not based on what other users watched.

---

### Step by Step

**Step 1 — Data**
We used the TMDB 5000 Movie Dataset from Kaggle (~4,800 movies) with
genres, cast, crew, keywords and descriptions.

**Step 2 — Tags**
We combined each movie's genre, cast, director, keywords and overview
into one block of text called *tags*.

**Step 3 — Vectorization**
We converted tags into numbers using two models:
- **CountVectorizer** — counts how many times each word appears
- **TF-IDF** — weights words by how rare and distinctive they are

**Step 4 — Cosine Similarity**
We measured similarity between every pair of movies.
Score of 1.0 = identical. Score of 0.0 = completely different.

**Step 5 — Recommendation**
When you pick a movie, we return the ones with the highest similarity scores.

---

### Why TF-IDF?
TF-IDF scored higher in our Precision@5 evaluation across 5 test movies.
It handles common words better by giving more weight to distinctive terms
like a specific director's name.

---

### References
1. Kaggle / TMDB. (2017). TMDB 5000 Movie Dataset. kaggle.com
2. Aggarwal, C. C. (2016). Recommender Systems: The Textbook. Springer.
3. Manning et al. (2008). Introduction to Information Retrieval. Cambridge.
4. Scikit-learn. (2024). TfidfVectorizer documentation. scikit-learn.org
5. Claude (Anthropic). (2025). AI coding assistance — adapted by the group.
    """)

# ── FOOTER ────────────────────────────────────────────────────
st.divider()
st.caption("🎬 Movie Recommendation System | TechCrush AI/ML Bootcamp | TMDB 5000 Dataset")
