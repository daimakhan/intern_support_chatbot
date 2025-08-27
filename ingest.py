import os, pickle
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, "data")
VECTOR_DIR = os.path.join(BASE, "vectorstore")
os.makedirs(VECTOR_DIR, exist_ok=True)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_rows():
    rows = []
    # FAQs
    faq_path = os.path.join(DATA, "faqs.csv")
    if os.path.exists(faq_path):
        faqs = pd.read_csv(faq_path)
        for _, r in faqs.iterrows():
            text = f"FAQ Q: {str(r['question']).strip()}  A: {str(r['answer']).strip()}"
            rows.append({
                "text": text,
                "source": "faqs.csv",
                "category": str(r.get("category", "general"))
            })
    # Tickets
    tickets_path = os.path.join(DATA, "tickets.csv")
    if os.path.exists(tickets_path):
        tix = pd.read_csv(tickets_path)
        for _, r in tix.iterrows():
            text = f"Ticket Issue: {str(r['issue']).strip()}  Resolution: {str(r['resolution']).strip()}"
            rows.append({
                "text": text,
                "source": "tickets.csv",
                "category": str(r.get("category", "general"))
            })
    return rows

def build_index(rows):
    embedder = SentenceTransformer(EMBED_MODEL)
    texts = [r["text"] for r in rows]
    vecs = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    vecs = vecs.astype("float32")

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    faiss.write_index(index, os.path.join(VECTOR_DIR, "index.faiss"))
    with open(os.path.join(VECTOR_DIR, "meta.pkl"), "wb") as f:
        pickle.dump(rows, f)

    print(f"Indexed {len(rows)} chunks. Saved to vectorstore/.")

if __name__ == "__main__":
    rows = load_rows()
    if not rows:
        raise SystemExit("No data found in data/ folder. Add CSVs and rerun.")
    build_index(rows)
