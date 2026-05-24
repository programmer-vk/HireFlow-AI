import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

RESUME_INDEX_NAME = "resume-hybrid-index"

TFIDF_PATH = "tfidf_vectorizer.pkl"

PROMPT_PATH = "prompt/prompt.yaml"

DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

LLM_MODEL_NAME = "gpt-5.1"
