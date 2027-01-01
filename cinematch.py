# ============================================================
# CineMatch AI - Movie Recommendation System
# Single-file Python application
# Based on the structure shown in the supplied screenshots.
# ============================================================

# Install dependencies (run once if needed):
# pip install gradio pandas scikit-learn

import sqlite3
import pandas as pd
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. MOVIE DATASET
# Columns: title, genre, overview, year, rating
# ============================================================

movies = [
    ["The Dark Knight", "Action Crime Drama",
     "A masked hero protects Gotham City while facing a criminal mastermind who spreads chaos.",
     2008, 9.0],
    ["Inception", "Action Sci-Fi Thriller",
     "A skilled thief enters people's dreams to steal secrets and is offered a dangerous task.",
     2010, 8.8],
    ["Interstellar", "Adventure Drama Sci-Fi",
     "Astronauts travel through a wormhole in search of a new home for humanity.",
     2014, 8.7],
    ["Titanic", "Drama Romance",
     "A young couple from different social backgrounds fall in love aboard a doomed ocean liner.",
     1997, 7.9],
    ["The Avengers", "Action Adventure Sci-Fi",
     "Superheroes unite to defend Earth against a powerful invading enemy.",
     2012, 8.0],
    ["Iron Man", "Action Adventure Sci-Fi",
     "A genius engineer builds a high-tech suit and becomes an armored superhero.",
     2008, 7.9],
    ["The Matrix", "Action Sci-Fi",
     "A hacker discovers that reality is a simulation and joins a fight to free humanity.",
     1999, 8.7],
    ["Avatar", "Action Adventure Fantasy",
     "A marine explores an alien world and becomes involved in the struggle of its people.",
     2009, 7.9],
    ["Joker", "Crime Drama Thriller",
     "A troubled comedian faces rejection and gradually transforms into a notorious figure.",
     2019, 8.4],
    ["The Prestige", "Drama Mystery Thriller",
     "Two rival magicians become obsessed with creating the ultimate stage illusion.",
     2006, 8.5],
    ["Gladiator", "Action Adventure Drama",
     "A Roman general seeks revenge after betrayal destroys his life and family.",
     2000, 8.5],
    ["The Godfather", "Crime Drama",
     "The leader of a powerful crime family passes control to his reluctant son.",
     1972, 9.2],
    ["Avengers Endgame", "Action Adventure Drama",
     "The remaining heroes unite for a final attempt to reverse a devastating catastrophe.",
     2019, 8.4],
    ["Doctor Strange", "Action Adventure Fantasy",
     "A surgeon discovers the mystic arts after a life-changing accident.",
     2016, 7.5],
    ["The Martian", "Adventure Drama Sci-Fi",
     "An astronaut stranded on Mars uses science and ingenuity to survive.",
     2015, 8.0],
    ["John Wick", "Action Crime Thriller",
     "A retired assassin returns to the criminal underworld after a personal tragedy.",
     2014, 7.4],
    ["Spider-Man", "Action Adventure Fantasy",
     "A young hero learns responsibility while protecting his city from dangerous villains.",
     2002, 7.4],
    ["Jurassic Park", "Adventure Sci-Fi Thriller",
     "Scientists create a theme park filled with cloned dinosaurs, but the experiment goes wrong.",
     1993, 8.2],
    ["Finding Nemo", "Adventure Animation Comedy",
     "A father fish crosses the ocean to find his missing son.",
     2003, 8.2],
    ["Toy Story", "Adventure Animation Comedy",
     "Toys come to life when humans are away, and two toys learn to work together.",
     1995, 8.3],
]

df = pd.DataFrame(
    movies,
    columns=["title", "genre", "overview", "year", "rating"]
)


# ============================================================
# 2. DATABASE
# Stores favorites and user ratings in cinematch.db
# ============================================================

conn = sqlite3.connect("cinematch.db", check_same_thread=False)

conn.execute("""
CREATE TABLE IF NOT EXISTS favorites (
    title TEXT PRIMARY KEY
)
""")

conn.execute("""
CREATE TABLE IF NOT EXISTS ratings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    rating INTEGER NOT NULL
)
""")

conn.commit()


# ============================================================
# 3. MACHINE LEARNING - TF-IDF
# ============================================================

df["features"] = df["genre"].fillna("") + " " + df["overview"].fillna("")

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["features"])

similarity = cosine_similarity(tfidf_matrix)


# ============================================================
# 4. RECOMMENDATION ENGINE
# ============================================================

def recommend_movies(movie_name, top_n=5):
    if not movie_name:
        return "Please select a movie."

    matches = df.index[df["title"].str.lower() == movie_name.lower()].tolist()

    if not matches:
        return "Movie not found."

    movie_index = matches[0]

    scores = list(enumerate(similarity[movie_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    scores = [
        item for item in scores
        if item[0] != movie_index
    ][:int(top_n)]

    result = f"# 🎯 Movies Similar to {movie_name}\n\n"

    for index, score in scores:
        movie = df.iloc[index]
        percentage = round(float(score) * 100, 2)

        result += f"""
### 🎬 {movie['title']}
- **Genre:** {movie['genre']}
- **Year:** {movie['year']}
- **Rating:** ⭐ {movie['rating']}/10
- **Similarity:** {percentage}%

{movie['overview']}

---
"""

    return result


# ============================================================
# 5. SEARCH MOVIES
# ============================================================

def search_movies(query):
    if not query or not query.strip():
        return "Please enter a movie title, genre, or keyword."

    query = query.strip().lower()

    matches = df[
        df["title"].str.lower().str.contains(query, na=False)
        | df["genre"].str.lower().str.contains(query, na=False)
        | df["overview"].str.lower().str.contains(query, na=False)
    ]

    if matches.empty:
        return "No movies found."

    result = f"# 🔎 Search Results ({len(matches)} movies)\n\n"

    for _, movie in matches.iterrows():
        result += f"""
### 🎬 {movie['title']}
- **Genre:** {movie['genre']}
- **Year:** {movie['year']}
- **Rating:** ⭐ {movie['rating']}/10

{movie['overview']}

---
"""

    return result


# ============================================================
# 6. FAVORITES
# ============================================================

def add_favorite(movie_name):
    if not movie_name:
        return "Please select a movie."

    exists = df[df["title"] == movie_name]
    if exists.empty:
        return "Movie not found."

    try:
        conn.execute(
            "INSERT INTO favorites (title) VALUES (?)",
            (movie_name,)
        )
        conn.commit()
        return f"✅ {movie_name} added to your favorites."
    except sqlite3.IntegrityError:
        return f"ℹ️ {movie_name} is already in your favorites."


def show_favorites():
    favorites = pd.read_sql_query(
        "SELECT title FROM favorites ORDER BY title",
        conn
    )

    if favorites.empty:
        return "Your favorites list is empty."

    result = "# ❤️ Your Favorite Movies\n\n"
    for title in favorites["title"]:
        result += f"- {title}\n"

    return result


def remove_favorite(movie_name):
    if not movie_name:
        return "Please select a movie."

    cursor = conn.execute(
        "DELETE FROM favorites WHERE title = ?",
        (movie_name,)
    )
    conn.commit()

    if cursor.rowcount:
        return f"✅ {movie_name} removed from favorites."

    return f"{movie_name} was not in your favorites."


# ============================================================
# 7. USER RATINGS
# ============================================================

def save_rating(movie_name, rating):
    if not movie_name:
        return "Please select a movie."

    if rating is None:
        return "Please choose a rating."

    conn.execute(
        "INSERT INTO ratings (title, rating) VALUES (?, ?)",
        (movie_name, int(rating))
    )
    conn.commit()

    return f"✅ Your rating for {movie_name} ({int(rating)}/10) has been saved."


def show_ratings():
    ratings = pd.read_sql_query(
        """
        SELECT title, rating
        FROM ratings
        ORDER BY id DESC
        """,
        conn
    )

    if ratings.empty:
        return "No user ratings have been saved yet."

    return ratings.to_markdown(index=False)


# ============================================================
# 8. MOVIE CATALOG
# ============================================================

def show_all_movies():
    return df[["title", "genre", "year", "rating"]].to_markdown(index=False)


# ============================================================
# 9. GRADIO USER INTERFACE
# ============================================================

movie_choices = df["title"].tolist()

with gr.Blocks(title="CineMatch AI - Movie Recommendation System") as app:
    gr.Markdown(
        """
        # 🎬 CineMatch AI
        ### Smart Movie Recommendation System
        Discover movies, find similar titles, and manage your favorites.
        """
    )

    with gr.Tab("🎯 Recommendations"):
        gr.Markdown("Choose a movie to discover similar movies.")
        recommendation_movie = gr.Dropdown(
            choices=movie_choices,
            label="Select a movie",
            value=movie_choices[0]
        )
        number_of_recommendations = gr.Slider(
            minimum=1,
            maximum=10,
            value=5,
            step=1,
            label="Number of recommendations"
        )
        recommend_button = gr.Button("Recommend Movies", variant="primary")
        recommendation_output = gr.Markdown()

        recommend_button.click(
            fn=recommend_movies,
            inputs=[recommendation_movie, number_of_recommendations],
            outputs=recommendation_output
        )

    with gr.Tab("🔎 Search"):
        search_input = gr.Textbox(
            label="Search",
            placeholder="Enter a title, genre, or keyword..."
        )
        search_button = gr.Button("Search Movies")
        search_output = gr.Markdown()

        search_button.click(
            fn=search_movies,
            inputs=search_input,
            outputs=search_output
        )

    with gr.Tab("❤️ Favorites"):
        favorite_movie = gr.Dropdown(
            choices=movie_choices,
            label="Select a movie"
        )
        with gr.Row():
            add_button = gr.Button("Add to Favorites")
            remove_button = gr.Button("Remove from Favorites")

        favorite_message = gr.Markdown()
        show_favorites_button = gr.Button("Show My Favorites")
        favorites_output = gr.Markdown()

        add_button.click(
            fn=add_favorite,
            inputs=favorite_movie,
            outputs=favorite_message
        )
        remove_button.click(
            fn=remove_favorite,
            inputs=favorite_movie,
            outputs=favorite_message
        )
        show_favorites_button.click(
            fn=show_favorites,
            inputs=None,
            outputs=favorites_output
        )

    with gr.Tab("⭐ Rate Movies"):
        rating_movie = gr.Dropdown(
            choices=movie_choices,
            label="Select a movie"
        )
        user_rating = gr.Slider(
            minimum=1,
            maximum=10,
            value=8,
            step=1,
            label="Your rating"
        )
        save_rating_button = gr.Button("Save Rating", variant="primary")
        rating_message = gr.Markdown()
        show_ratings_button = gr.Button("Show Saved Ratings")
        ratings_output = gr.Markdown()

        save_rating_button.click(
            fn=save_rating,
            inputs=[rating_movie, user_rating],
            outputs=rating_message
        )
        show_ratings_button.click(
            fn=show_ratings,
            inputs=None,
            outputs=ratings_output
        )

    with gr.Tab("🎞️ All Movies"):
        gr.Markdown("Browse the movie dataset.")
        catalog_button = gr.Button("Show Movie Catalog")
        catalog_output = gr.Markdown()

        catalog_button.click(
            fn=show_all_movies,
            inputs=None,
            outputs=catalog_output
        )

    gr.Markdown(
        """
        ---
        **CineMatch AI** | Content-based filtering using TF-IDF and cosine similarity
        """
    )


# ============================================================
# 10. LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":
    app.launch(share=True)
