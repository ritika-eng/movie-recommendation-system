import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Movie Recommendation System")
st.write("Choose a movie you enjoy and discover similar movies.")

@st.cache_data
def load_movies():
    df = pd.read_csv("data/movies.csv")
    df["content"] = (df["genres"].fillna("") + " " + df["overview"].fillna("")).str.lower()
    return df

@st.cache_resource
def make_similarity(content):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(content)
    return cosine_similarity(matrix)

try:
    movies = load_movies()
    similarity = make_similarity(movies["content"])
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

choice = st.selectbox("Select a movie", sorted(movies["title"].tolist()))
count = st.slider("Number of recommendations", 3, 10, 5)

if st.button("Recommend movies", type="primary"):
    idx = movies.index[movies["title"] == choice][0]
    ranked = sorted(enumerate(similarity[idx]), key=lambda x: x[1], reverse=True)
    st.subheader(f"Because you liked {choice}:")
    shown = 0
    for movie_idx, score in ranked:
        if movie_idx == idx:
            continue
        movie = movies.iloc[movie_idx]
        with st.container(border=True):
            st.markdown(f"**{shown + 1}. {movie['title']} ({movie['year']})**")
            st.caption(movie["genres"])
            st.write(movie["overview"])
            st.caption(f"Similarity score: {score:.2f}")
        shown += 1
        if shown == count:
            break

st.divider()
st.caption("Demo project using TF-IDF and cosine similarity.")
