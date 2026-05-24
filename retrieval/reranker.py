from sentence_transformers import CrossEncoder
from config.settings import RERANK_MODEL_NAME

rerank_model = CrossEncoder(RERANK_MODEL_NAME)


def reranker_crossencoder(query, results):
    pairs = [(query, r["preview"]) for r in results]
    scores = rerank_model.predict(pairs)

    rescored = []
    for r, s in zip(results, scores):
        r2 = dict(r)
        r2["rerank_cross_score"] = float(s)
        rescored.append(r2)

    return sorted(rescored, key=lambda x: x["rerank_cross_score"], reverse=True)
