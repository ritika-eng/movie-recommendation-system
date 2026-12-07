# Movie Recommendation System

A beginner-friendly content-based movie recommender built with Python, Streamlit, pandas and scikit-learn.

## Features
- Select a movie from a dropdown.
- Recommend similar movies using genre and story description.
- Choose the number of recommendations.

## Dataset
This project includes a small sample dataset of 30 movies in `data/movies.csv`. It is for learning and demonstration.

## Run on Windows

Open PowerShell in this project folder and run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, you can skip activation and run `python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`.

## How it works
1. Combines movie genres and plot summaries.
2. Converts text into TF-IDF vectors.
3. Calculates cosine similarity between movies.
4. Displays the most similar movies, excluding the selected movie.

## Technologies
Python, Streamlit, Pandas, Scikit-learn, TF-IDF, Cosine Similarity.

## Future improvements
- Add a larger movie dataset.
- Add posters and user ratings.
- Explore collaborative filtering.
