import os
import time
import yaml
import chromadb
from dotenv import load_dotenv
from groq import Groq
from app.embeddings import embed_texts, embed_query

# Load .env file so os.getenv works
load_dotenv()

# Load config
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Initialize Groq client once
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Initialize ChromaDB — runs in memory (no disk, no cost, resets each run)
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"}  # cosine similarity for semantic search
)

def load_documents(documents: list[dict]):
    """
    Load documents into ChromaDB vector store.
    
    Each document must have:
      - 'id': unique string identifier
      - 'text': the content to store and search
    
    Why we store embeddings: At search time, we convert the
    user's question into a vector and find the most similar
    document vectors. This is semantic search — it finds
    relevant docs even if exact words don't match.
    """
    texts = [doc["text"] for doc in documents]
    ids = [doc["id"] for doc in documents]
    embeddings = embed_texts(texts)

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids
    )
    print(f"Loaded {len(documents)} documents into knowledge base.")

def retrieve_context(question: str) -> list[str]:
    """
    Find the most relevant document chunks for a question.
    Returns top_k most similar chunks.
    """
    query_embedding = embed_query(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=config["rag"]["top_k"]
    )
    return results["documents"][0]  # list of text chunks

def answer_question(question: str) -> dict:
    """
    Full RAG pipeline: retrieve context → generate answer.
    
    Returns a dict with everything needed for evaluation:
    - answer: the LLM's response
    - contexts: the retrieved chunks used
    - question: original question (for Ragas)
    - latency_seconds: how long it took
    - tokens: usage stats
    
    Why return all this: Evaluation tools (Ragas, pytest)
    need more than just the answer. They need to see what
    context was retrieved to check faithfulness, and timing
    to check latency thresholds.
    """
    start_time = time.time()

    # Step 1: Retrieve relevant context
    contexts = retrieve_context(question)
    context_text = "\n\n".join(contexts)

    # Step 2: Generate answer using retrieved context
    response = groq_client.chat.completions.create(
        model=config["model"]["chat"],
        temperature=config["model"]["temperature"],
        max_tokens=config["model"]["max_tokens"],
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer the user's question "
                    "using ONLY the information provided in the context below. "
                    "If the context doesn't contain enough information, say "
                    "'I don't have enough information to answer this.' "
                    "Do not use any outside knowledge.\n\n"
                    f"Context:\n{context_text}"
                )
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )

    latency = round(time.time() - start_time, 3)

    return {
        "question": question,
        "answer": response.choices[0].message.content,
        "contexts": contexts,
        "latency_seconds": latency,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "model": config["model"]["chat"]
    }