import pickle
import numpy as np
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

from config.settings import PINECONE_API_KEY, RESUME_INDEX_NAME, TFIDF_PATH, DENSE_MODEL_NAME

dense_model = SentenceTransformer(DENSE_MODEL_NAME)

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(RESUME_INDEX_NAME)


def hybrid_query(query_text, alpha=0.5, top_k=8):
    with open(TFIDF_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    q_dense = dense_model.encode([query_text], normalize_embeddings=True)[0]
    q_dense = (np.asarray(q_dense, dtype=float) * (1.0 - alpha)).tolist()

    q_sparse_csr = vectorizer.transform([query_text]).tocoo()

    if q_sparse_csr.nnz == 0:
        q_sparse = {"indices": [0], "values": [0.0]}
    else:
        q_sparse = {
            "indices": q_sparse_csr.col.tolist(),
            "values": (q_sparse_csr.data.astype(float) * alpha).tolist(),
        }

    res = index.query(
        vector=q_dense,
        sparse_vector=q_sparse,
        top_k=top_k,
        include_metadata=True,
    )

    out = []
    for m in res.get("matches", []):
        md = m.get("metadata", {}) or {}
        text = md.get("text", "") or ""
        preview = " ".join(text.split()[:120])
        out.append({
            "id": m["id"],
            "score": float(m["score"]),
            "preview": preview,
            "metadata": md,
        })

    return out
