import pandas as pd
import numpy as np
import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Semantic Book Recommender",
    page_icon="📚",
    layout="wide",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif;
}

.stApp {
    background-color: #0f0e0c;
    color: #f0ece4;
}

section[data-testid="stSidebar"] {
    background-color: #181714;
    border-right: 1px solid #2a2824;
}

.stTextInput > div > div > input,
.stSelectbox > div > div {
    background-color: #1e1c18 !important;
    color: #f0ece4 !important;
    border: 1px solid #3a3630 !important;
    border-radius: 6px !important;
}

.stButton > button {
    background-color: #c9a96e;
    color: #0f0e0c;
    border: none;
    border-radius: 6px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    letter-spacing: 0.05em;
    padding: 0.5rem 1.5rem;
    width: 100%;
    transition: background-color 0.2s;
}

.stButton > button:hover {
    background-color: #e2bf87;
    color: #0f0e0c;
}

.book-card {
    background-color: #1a1814;
    border: 1px solid #2a2824;
    border-radius: 10px;
    padding: 0.75rem;
    height: 100%;
    transition: border-color 0.2s;
}

.book-card:hover {
    border-color: #c9a96e;
}

.book-card img {
    width: 100%;
    border-radius: 6px;
    object-fit: cover;
    aspect-ratio: 2/3;
}

.book-title {
    font-family: 'Playfair Display', serif;
    font-size: 0.85rem;
    font-weight: 700;
    color: #f0ece4;
    margin-top: 0.5rem;
    margin-bottom: 0.2rem;
    line-height: 1.3;
}

.book-author {
    font-size: 0.75rem;
    color: #c9a96e;
    margin-bottom: 0.4rem;
}

.book-desc {
    font-size: 0.72rem;
    color: #9a9488;
    line-height: 1.5;
}

.hero {
    padding: 2.5rem 0 1.5rem 0;
    border-bottom: 1px solid #2a2824;
    margin-bottom: 2rem;
}

.hero h1 {
    font-size: 2.8rem;
    color: #f0ece4;
    margin: 0;
    line-height: 1.1;
}

.hero p {
    color: #9a9488;
    font-size: 1rem;
    margin-top: 0.5rem;
}

.section-label {
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #c9a96e;
    margin-bottom: 0.3rem;
}
</style>
""", unsafe_allow_html=True)


# ── Data & model loading (cached) ──────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading book data and embedding model...")
def load_data_and_model():
    books = pd.read_csv("books_with_emotions.csv")
    books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
    books["large_thumbnail"] = np.where(
        books["large_thumbnail"].isna(),
        "cover-not-found.jpg",
        books["large_thumbnail"],
    )

    raw_documents = TextLoader("tagged_description.txt", encoding="utf-8").load()
    text_splitter = CharacterTextSplitter(
        separator="\n", chunk_size=2000, chunk_overlap=0, is_separator_regex=False
    )
    documents = text_splitter.split_documents(raw_documents)
    db_books = Chroma.from_documents(
        documents,
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )
    return books, db_books

books, db_books = load_data_and_model()
categories = ["All"] + sorted(books["simple_categories"].dropna().unique())
tones = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]


# ── Recommendation logic ───────────────────────────────────────────────────────
def retrieve_semantic_recommendations(
    query: str,
    category: str = "All",
    tone: str = "All",
    initial_top_k: int = 50,
    final_top_k: int = 16,
) -> pd.DataFrame:
    recs = db_books.similarity_search(query, k=initial_top_k)
    books_list = [int(rec.page_content.strip('"').split()[0]) for rec in recs]
    book_recs = books[books["isbn13"].isin(books_list)].head(initial_top_k)

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category].head(final_top_k)
    else:
        book_recs = book_recs.head(final_top_k)

    tone_map = {
        "Happy": "joy",
        "Surprising": "surprise",
        "Angry": "anger",
        "Suspenseful": "fear",
        "Sad": "sadness",
    }
    if tone in tone_map:
        book_recs = book_recs.sort_values(by=tone_map[tone], ascending=False)

    return book_recs


# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>Semantic Book<br>Recommender</h1>
    <p>Describe the book you're looking for — we'll find it.</p>
</div>
""", unsafe_allow_html=True)

# Controls
col1, col2, col3, col4 = st.columns([4, 2, 2, 1])

with col1:
    st.markdown('<div class="section-label">What are you looking for?</div>', unsafe_allow_html=True)
    query = st.text_input("", placeholder="e.g. A story about forgiveness and redemption", label_visibility="collapsed")

with col2:
    st.markdown('<div class="section-label">Category</div>', unsafe_allow_html=True)
    category = st.selectbox("", categories, label_visibility="collapsed")

with col3:
    st.markdown('<div class="section-label">Emotional tone</div>', unsafe_allow_html=True)
    tone = st.selectbox("", tones, label_visibility="collapsed")

with col4:
    st.markdown('<div class="section-label">&nbsp;</div>', unsafe_allow_html=True)
    search = st.button("Search")

st.markdown("<hr style='border-color:#2a2824; margin: 1.5rem 0'>", unsafe_allow_html=True)

# Results
if search and query.strip():
    with st.spinner("Finding your next favourite book..."):
        results = retrieve_semantic_recommendations(query, category, tone)

    st.markdown(f"<p style='color:#9a9488; font-size:0.85rem; margin-bottom:1.5rem'>Showing {len(results)} recommendations</p>", unsafe_allow_html=True)

    cols = st.columns(8)
    for idx, (_, row) in enumerate(results.iterrows()):
        desc_words = row["description"].split()
        short_desc = " ".join(desc_words[:25]) + "..."

        authors_split = row["authors"].split(";")
        if len(authors_split) == 2:
            authors_str = f"{authors_split[0]} & {authors_split[1]}"
        elif len(authors_split) > 2:
            authors_str = f"{', '.join(authors_split[:-1])} & {authors_split[-1]}"
        else:
            authors_str = row["authors"]

        with cols[idx % 8]:
            st.markdown(f"""
            <div class="book-card">
                <img src="{row['large_thumbnail']}" alt="{row['title']}">
                <div class="book-title">{row['title']}</div>
                <div class="book-author">{authors_str}</div>
                <div class="book-desc">{short_desc}</div>
            </div>
            """, unsafe_allow_html=True)

elif search and not query.strip():
    st.warning("Please enter a description to search for books.")
else:
    st.markdown("<p style='color:#9a9488; text-align:center; padding: 4rem 0'>Enter a description above to get started.</p>", unsafe_allow_html=True)