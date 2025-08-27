import os, json, time, pickle
import numpy as np

from sentence_transformers import SentenceTransformer, util
import faiss

from transformers import pipeline

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QA_MODEL = "deepset/roberta-base-squad2"

VECTOR_DIR = os.path.join(os.path.dirname(__file__), "vectorstore")
INDEX_PATH = os.path.join(VECTOR_DIR, "index.faiss")
META_PATH = os.path.join(VECTOR_DIR, "meta.pkl")

class RAGPipeline:
    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        self.embedder = SentenceTransformer(DEFAULT_EMBED_MODEL)
        self.qa = pipeline("question-answering", model=QA_MODEL)
        self._load_index()

    def _load_index(self):
        if not (os.path.exists(INDEX_PATH) and os.path.exists(META_PATH)):
            raise FileNotFoundError("Vector index not found. Please run: python ingest.py")
        self.index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "rb") as f:
            self.meta = pickle.load(f)

    def rebuild(self):
        """Reload index from disk after re-ingestion."""
        self._load_index()

    def _embed(self, texts):
        vecs = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        return vecs.astype("float32")

    def retrieve(self, query: str, top_k: int = None):
        if top_k is None: top_k = self.top_k
        qv = self._embed(query)
        scores, idxs = self.index.search(qv, top_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1: 
                continue
            md = self.meta[idx]
            results.append({
                "score": float(score),
                "text": md["text"],
                "source": md["source"],
                "category": md["category"]
            })
        return results

    def generate_answer(self, question: str, retrieved):
        context = "\n\n".join([r["text"] for r in retrieved])
        if not context.strip():
            return "", 0.0

        try:
            out = self.qa(question=question, context=context)
            answer = out.get("answer", "").strip()
            score = float(out.get("score", 0.0))
        except Exception as e:
            answer = ""
            score = 0.0

        return answer, score

    def answer(self, question: str, score_threshold: float = 0.20):
        retrieved = self.retrieve(question, self.top_k)
        answer, score = self.generate_answer(question, retrieved)

        if (not answer) or (score < score_threshold):
            # Fallback: synthesize an answer from top retrieved snippets
            bullets = []
            for r in retrieved[:3]:
                bullets.append(f"- {r['text']} (source: {r['source']}, cat: {r['category']})")
            if bullets:
                synth = "I've received this information:\n" + "\n".join(bullets)
            else:
                synth = "Sorry, I don't have the information for that."
            return synth, retrieved

        return answer, retrieved

    def answer_stream(self, question: str, score_threshold: float = 0.20, delay: float = 0.03):
        """Yield tokens one by one for Streamlit streaming UI."""
        answer, sources = self.answer(question, score_threshold)
        # Tokenize by spaces + punctuation for smoother stream
        chunk = ""
        for ch in answer:
            chunk += ch
            if ch in " .,;!?\\n":
                yield chunk
                chunk = ""
                time.sleep(delay)
        if chunk:
            yield chunk
        # Yield sources afterwards as a small "footer"
        yield "\\n\\n**Sources:** " + "; ".join(
            [f"{s['source']} ({s['category']})" for s in sources[:3]]
        )
