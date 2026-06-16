import os
import json
import numpy as np
from datetime import datetime
from urllib.parse import urlparse, parse_qs, unquote
import datetime

# Imports for webpage, URL resolver, ML functions
import streamlit as st
from sentence_transformers import SentenceTransformer
import feedparser
import trafilatura
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

# Kokoro Imports -> For Audio
from kokoro import KPipeline
import soundfile as sf  # or torchaudio
import io

# ────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

ARTICLES_FILE    = os.path.join(DATA_DIR, "articles.json")
EMBEDDINGS_FILE  = os.path.join(DATA_DIR, "embeddings.npy")
FEEDBACK_FILE    = os.path.join(DATA_DIR, "feedback.json")

QUERIES       = ["AI Governance"]          # ← change / extend here
MAX_PER_QUERY = 12
MODEL_NAME    = "BAAI/bge-base-en-v1.5"

st.set_page_config(page_title="Personal News Ranker", layout="wide")

# Load model once
@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)

model = load_model()

# Cache the pipeline
@st.cache_resource
def load_tts():
    pipeline = KPipeline(lang_code='a')  # 'a' for American English, 'b' for British, etc.
    return pipeline

tts_pipeline = load_tts()

# ────────────────────────────────────────────────
# HELPERS
# ────────────────────────────────────────────────

def debug_log(message: str, level: str = "INFO"):
    """Write debug info to data/debug.log"""
    log_path = os.path.join(DATA_DIR, "debug.log")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] [{level}] {message}\n")
    except Exception as e:
        st.error(f"Failed to write log: {e}")

def decode_bing_url(wrapper: str) -> str:
    try:
        parsed = urlparse(wrapper)
        params = parse_qs(parsed.query)
        if "url" in params:
            return unquote(params["url"][0])
    except:
        pass
    return wrapper

@st.cache_data(ttl="30min", show_spinner="Fetching RSS…")
def fetch_bing_rss():
    items = []
    for q in QUERIES:
        url = f"https://www.bing.com/news/search?q={q.replace(' ', '+')}&format=rss&count={MAX_PER_QUERY}"
        feed = feedparser.parse(url)
        for entry in feed.entries:
            link = entry.get("link", "")
            real_url = decode_bing_url(link)
            if real_url.startswith("http"):
                items.append({
                    "title": entry.get("title", "No title"),
                    "url": real_url,
                    "published": entry.get("published", ""),
                })
    return items

def get_article_text(url: str) -> str | None:
    try:
        downloaded = trafilatura.fetch_url(url, timeout=20)
        if not downloaded:
            return None

        # Very aggressive cleaning for news sites like TechRadar
        text = trafilatura.extract(
            downloaded,
            favor_precision=True,      # This is key — prefers cleaner output
            include_comments=False,
            include_tables=False,
            include_formatting=False,
            deduplicate=True,
            min_output_size=500,       # Increase minimum size
            no_fallback=False          # Allow fallback if needed
        )

        if not text or len(text.strip()) < 500:
            return None

        cleaned = clean_techradar_boilerplate(text)
        
        # Final check
        if len(cleaned.strip()) < 450:
            debug_log(f"get article text drops out early")
            return None

        debug_log(f"debug log is working")
        return cleaned

    except Exception as e:
        print(f"Extraction error {url}: {e}")
        return None


def clean_techradar_boilerplate(text: str) -> str:
    """Targeted cleaner for TechRadar-style junk."""
    if not text:
        return ""

    # Split into lines for easier filtering
    lines = text.split('\n')
    cleaned_lines = []
    
    skip_phrases = [
        "sign up to the", "techradar pro newsletter", 
        "you are now subscribed", "newsletter sign-up was successful",
        "get all the top news", "your newsletter sign-up",
        "article continues below", "global ai practice leader",
        "stay updated", "subscribe to", "successfully subscribed"
    ]

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        lower_line = stripped.lower()

        # Skip any line containing these phrases
        if any(phrase in lower_line for phrase in skip_phrases):
            continue

        # Skip very short promotional lines
        if len(stripped) < 100 and any(word in lower_line for word in ["sign up", "subscribe", "newsletter"]):
            continue

        # Skip all-uppercase short lines (common in banners)
        if stripped.isupper() and len(stripped) < 150:
            continue

        cleaned_lines.append(line)

    cleaned_text = '\n'.join(cleaned_lines).strip()

    # Extra cut-off for the common "Article continues below" pattern
    if "article continues below" in cleaned_text.lower():
        parts = cleaned_text.lower().split("article continues below")
        cleaned_text = parts[0].strip()

    # One final aggressive pass: remove anything before the first substantial paragraph
    paragraphs = [p.strip() for p in cleaned_text.split('\n\n') if p.strip()]
    if paragraphs and len(paragraphs[0]) < 120:   # If first paragraph looks like junk
        cleaned_text = '\n\n'.join(paragraphs[1:])

    return cleaned_text.strip()

# ────────────────────────────────────────────────
# PERSISTENCE
# ────────────────────────────────────────────────
def load_articles():
    if os.path.exists(ARTICLES_FILE):
        with open(ARTICLES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_articles(arts):
    with open(ARTICLES_FILE, "w", encoding="utf-8") as f:
        json.dump(arts, f, ensure_ascii=False, indent=2)

def load_embeddings():
    if os.path.exists(EMBEDDINGS_FILE):
        arr = np.load(EMBEDDINGS_FILE)
        return normalize(arr) if len(arr) > 0 else arr
    return np.zeros((0, 768))

def save_embeddings(arr):
    np.save(EMBEDDINGS_FILE, arr)

def load_feedback():
    if os.path.exists(FEEDBACK_FILE):
        with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
            d = json.load(f)
            return {
                "liked_urls": d.get("liked_urls", []),
                "disliked_urls": d.get("disliked_urls", [])
            }
    return {"liked_urls": [], "disliked_urls": []}

def save_feedback(d):
    with open(FEEDBACK_FILE, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)

# ────────────────────────────────────────────────
# SESSION STATE INIT
# ────────────────────────────────────────────────
if "articles" not in st.session_state:
    st.session_state.articles = load_articles()
if "embeddings" not in st.session_state:
    st.session_state.embeddings = load_embeddings()
if "feedback" not in st.session_state:
    st.session_state.feedback = load_feedback()

# ────────────────────────────────────────────────
# UI
# ────────────────────────────────────────────────
st.title("Personal AI News Ranker – AI Governance")
st.caption("Like / dislike articles → get better ranking tomorrow")

col_fetch, col_status = st.columns([1, 3])

with col_fetch:
    if st.button("Fetch new articles", type="primary", use_container_width=True):
        with st.spinner("Fetching & processing new articles…"):
            new_items = fetch_bing_rss()

            url_to_idx = {a["url"]: i for i, a in enumerate(st.session_state.articles)}
            added = 0

            for item in new_items:
                url = item["url"]
                if url in url_to_idx:
                    continue

                text = get_article_text(url)
                if not text:
                    continue

                st.session_state.articles.append({
                    "url": url,
                    "title": item["title"],
                    "text": text,
                    "fetched": datetime.now().isoformat(),
                })

                emb = model.encode([text])[0]
                st.session_state.embeddings = np.vstack([
                    st.session_state.embeddings,
                    emb
                ]) if len(st.session_state.embeddings) > 0 else np.array([emb])

                added += 1

            if added > 0:
                st.session_state.embeddings = normalize(st.session_state.embeddings)
                save_articles(st.session_state.articles)
                save_embeddings(st.session_state.embeddings)
                st.success(f"Added {added} new articles")
            else:
                st.info("No new usable articles found")

# ────────────────────────────────────────────────
# RANKING LOGIC
# ────────────────────────────────────────────────
def get_user_vector():
    liked_embs = [st.session_state.embeddings[i] for i, a in enumerate(st.session_state.articles)
                  if a["url"] in st.session_state.feedback["liked_urls"]]
    disliked_embs = [st.session_state.embeddings[i] for i, a in enumerate(st.session_state.articles)
                     if a["url"] in st.session_state.feedback["disliked_urls"]]

    if not liked_embs and not disliked_embs:
        return None

    lmean = np.mean(liked_embs, axis=0) if liked_embs else np.zeros(768)
    dmean = np.mean(disliked_embs, axis=0) if disliked_embs else np.zeros(768)
    return lmean - dmean

def get_ranked():
    uv = get_user_vector()
    if uv is None:
        # newest first fallback
        sorted_idx = sorted(range(len(st.session_state.articles)),
                            key=lambda i: st.session_state.articles[i]["fetched"],
                            reverse=True)
    else:
        scores = cosine_similarity([uv], st.session_state.embeddings)[0]
        sorted_idx = np.argsort(scores)[::-1]

    return sorted_idx

# ────────────────────────────────────────────────
# DISPLAY ARTICLES
# ────────────────────────────────────────────────
if not st.session_state.articles:
    st.warning("No articles yet. Click **Fetch new articles** to start.")
else:
    ranked_idx = get_ranked()
    st.subheader(f"Ranked articles ({len(ranked_idx)})")

    for pos, idx in enumerate(ranked_idx[:10], 1):   # show top 10
        art = st.session_state.articles[idx]
        url = art["url"]

        with st.expander(f"#{pos}  {art['title']}", expanded=(pos <= 3)):
            st.write(art["text"][:600] + " …")
            st.caption(f"{art['fetched'][:10]}  |  {url}")

            cols = st.columns([1,1,4])
            with cols[0]:
                if st.button("❤️ Like", key=f"like_{idx}", use_container_width=True):
                    if url not in st.session_state.feedback["liked_urls"]:
                        st.session_state.feedback["liked_urls"].append(url)
                        st.session_state.feedback["disliked_urls"] = \
                            [u for u in st.session_state.feedback["disliked_urls"] if u != url]
                        save_feedback(st.session_state.feedback)
                        st.toast("Liked!", icon="❤️")
                        st.rerun()

            with cols[1]:
                if st.button("👎 Dislike", key=f"dislike_{idx}", use_container_width=True):
                    if url not in st.session_state.feedback["disliked_urls"]:
                        st.session_state.feedback["disliked_urls"].append(url)
                        st.session_state.feedback["liked_urls"] = \
                            [u for u in st.session_state.feedback["liked_urls"] if u != url]
                        save_feedback(st.session_state.feedback)
                        st.toast("Disliked", icon="👎")
                        st.rerun()

            # Audio
            with cols[2]:  # or add a new column    
                if st.button("🔊 Generate Audio", key=f"tts_{idx}", use_container_width=True):
                    with st.spinner("Generating audio... (this may take 10-60s depending on length)"):
                        text = art["text"]
                        
                        # Kokoro example - simple generation
                        audio_segments = []
                        for i, (gs, ps, audio) in enumerate(tts_pipeline(text, voice='af_heart', speed=1.0)):  
                            # 'af_heart', 'af_bella', etc. are voices
                            audio_segments.append(audio)
                        
                        # Combine segments if needed
                        full_audio = np.concatenate(audio_segments)
                        
                        # Save to file (optional, for persistence)
                        audio_path = os.path.join(DATA_DIR, f"audio_{idx}.wav")
                        sf.write(audio_path, full_audio, 24000)  # Kokoro is usually 24kHz
                        
                        # Play in Streamlit
                        st.audio(audio_path, format="audio/wav")
                        
                        # Download button
                        with open(audio_path, "rb") as f:
                            st.download_button(
                                label="📥 Download MP3/WAV",
                                data=f.read(),
                                file_name=f"{art['title'][:50]}.wav",
                                mime="audio/wav"
                            )

st.markdown("---")
st.caption("Data saved in `./data/`. Feedback improves ranking over time. Run daily → fetch new → give likes/dislikes.")