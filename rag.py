"""The RAG steps from the notebook, now reusable by FastAPI."""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
PDF_PATH = Path(__file__).resolve().parent / "data" / "HR Policy.pdf"


@lru_cache(maxsize=1)
def prepare_documents():
    # Download/load the embedding model and prepare the PDF once per process.
    from PyPDF2 import PdfReader
    from sentence_transformers import SentenceTransformer

    if not PDF_PATH.is_file():
        raise FileNotFoundError("Put HR Policy.pdf in the data folder.")
    reader = PdfReader(str(PDF_PATH))
    text = " ".join(" ".join((page.extract_text() or "") for page in reader.pages).split())
    if not text:
        raise ValueError("No readable text was found in the PDF.")
    chunks = [text[i:i + 300] for i in range(0, len(text), 300)]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    return chunks, model, embeddings


def answer_question(question):
    from google import genai
    from sklearn.metrics.pairwise import cosine_similarity

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY in your environment or .env file.")
    chunks, embedding_model, embeddings = prepare_documents()
    question_embedding = embedding_model.encode(question)
    best_chunk = chunks[cosine_similarity([question_embedding], embeddings).argmax()]
    prompt = f'''Answer the question using only the context below.
If the context does not contain the answer, say "I don't know".
Reply in the same language as the question.

Context: {best_chunk}

Question: {question}
Answer:'''
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"), contents=prompt
    )
    if not response.text:
        raise ValueError("The model returned an empty response.")
    return {"answer": response.text, "context": best_chunk}
