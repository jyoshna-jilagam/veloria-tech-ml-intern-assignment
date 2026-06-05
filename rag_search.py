"""
rag_search.py — Semantic Match Search Using Vector Embeddings
Veloria Tech ML Intern Assignment — Task 3 (Bonus)

What this does:
  1. Reads match_data.csv and converts each match into a natural-language sentence.
  2. Uses sentence-transformers to turn each sentence into a vector (embedding).
  3. Stores the vectors in ChromaDB (an in-memory vector store).
  4. Accepts a user query, embeds it the same way, and returns the 3 most
     semantically similar matches — even if the query uses different words.

Why this is useful (RAG context):
  A keyword search for "away team victory" would miss records that say
  "Australia won in India". Semantic search understands *meaning*, so it
  surfaces relevant results regardless of exact wording.

Install dependencies:
  pip install sentence-transformers chromadb pandas
"""

import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer


# ── 1. Load & Sentence-ify Match Records ──────────────────────────────────────

def load_matches(filepath="match_data.csv"):
    """Load CSV and return a list of dicts."""
    df = pd.read_csv(filepath)
    df = df.fillna("unknown")
    return df.to_dict(orient="records")


def match_to_sentence(match):
    """
    Convert a match dict into a readable English sentence.
    Example output:
      "India vs Australia at Wankhede Stadium on 2024-01-15.
       India won. Top scorer: Virat Kohli with 101 runs."
    """
    team1      = str(match.get("team1",      "Team A"))
    team2      = str(match.get("team2",      "Team B"))
    venue      = str(match.get("venue",      "an unknown venue"))
    date       = str(match.get("date",       "an unknown date"))
    result     = str(match.get("result",     "Result unknown"))
    top_scorer = str(match.get("top_scorer", "unknown"))
    top_score  = str(match.get("top_score",  "unknown"))

    sentence = (
        f"{team1} vs {team2} at {venue} on {date}. "
        f"{result}. "
        f"Top scorer: {top_scorer} with {top_score} runs."
    )
    return sentence


# ── 2. Build the Vector Store ─────────────────────────────────────────────────

def build_vector_store(matches, model):
    """
    Embed all match sentences and load them into a ChromaDB collection.
    Returns the collection object ready for querying.
    """
    client     = chromadb.Client()   # in-memory; no disk needed
    collection = client.create_collection(
        name="cricket_matches",
        metadata={"hnsw:space": "cosine"},   # cosine similarity for text
    )

    sentences = [match_to_sentence(m) for m in matches]
    ids       = [f"match_{i}" for i in range(len(matches))]

    print(f"[✓] Embedding {len(sentences)} match records...")
    embeddings = model.encode(sentences, show_progress_bar=True).tolist()

    collection.add(
        ids        = ids,
        embeddings = embeddings,
        documents  = sentences,
        metadatas  = matches,
    )

    print(f"[✓] Stored {len(ids)} vectors in ChromaDB.\n")
    return collection


# ── 3. Semantic Search Function ───────────────────────────────────────────────

def semantic_search(query, collection, model, top_k=3):
    """
    Embed the query and return the top_k most similar matches.

    Parameters
    ----------
    query      : str  — Natural language question from the user
    collection : chromadb collection
    model      : SentenceTransformer instance (shared to avoid reloading)
    top_k      : int  — Number of results to return

    Returns
    -------
    List of (sentence, metadata, distance) tuples
    """
    query_vec = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings = query_vec,
        n_results        = min(top_k, collection.count()),
    )

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "sentence":   doc,
            "metadata":   meta,
            "similarity": round(1 - dist, 4),  # cosine distance → similarity
        })

    return hits


def print_results(query, hits):
    """Pretty-print search results."""
    print(f"\n{'='*60}")
    print(f"  Query: \"{query}\"")
    print(f"{'='*60}")
    if not hits:
        print("  No results found.")
        return
    for i, hit in enumerate(hits, 1):
        print(f"\n  [{i}] Similarity: {hit['similarity']:.4f}")
        print(f"      {hit['sentence']}")
    print(f"{'='*60}\n")


# ── 4. Interactive Query Loop ─────────────────────────────────────────────────

def run_interactive(collection, model):
    """Let the user type queries until they type 'exit'."""
    print("\n--- Semantic Match Search ---")
    print("Type a query to search for relevant cricket matches.")
    print("Examples:")
    print("  • Show me matches where the away team won")
    print("  • Find high scoring matches in Australia")
    print("  • India wins at home")
    print("  • Matches with a top score above 90")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Your query: ").strip()
        if query.lower() in ("exit", "quit", "q", ""):
            print("Goodbye!")
            break
        hits = semantic_search(query, collection, model)
        print_results(query, hits)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load the embedding model (downloads ~90 MB on first run, then cached)
    print("[→] Loading sentence-transformer model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("[✓] Model loaded.\n")

    # Load match data
    matches = load_matches("match_data.csv")

    # Show what sentences look like
    print("Sample match sentences:")
    for m in matches[:3]:
        print(f"  • {match_to_sentence(m)}")
    print()

    # Build in-memory vector store
    collection = build_vector_store(matches, model)

    # Run a few demo queries automatically
    demo_queries = [
        "matches where the away team won",
        "high scoring match in Melbourne",
        "India batting performance",
    ]
    print("--- Automated Demo Queries ---")
    for q in demo_queries:
        hits = semantic_search(q, collection, model)
        print_results(q, hits)

    # Then open interactive mode
    run_interactive(collection, model)


if __name__ == "__main__":
    main()
