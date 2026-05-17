"""
Smoke tests — verify the basic pipeline works end to end.
These run in under 10 seconds and catch setup/config errors
before you run the expensive evaluation suite.
"""
import pytest
from app.rag_chatbot import load_documents, answer_question, collection

# Sample documents to load for testing
SAMPLE_DOCS = [
    {
        "id": "doc1",
        "text": "Python is a high-level programming language created by Guido van Rossum in 1991. It is known for its simple syntax and readability."
    },
    {
        "id": "doc2",
        "text": "pytest is a testing framework for Python. It makes it easy to write simple tests and supports fixtures, parametrize, and plugins."
    },
    {
        "id": "doc3",
        "text": "ChromaDB is an open-source vector database. It stores text embeddings and allows semantic similarity search."
    }
]

@pytest.fixture(autouse=True)
def setup_knowledge_base():
    """
    Load sample docs before each test, clear after.
    autouse=True means this runs automatically for every
    test in this file without needing to call it explicitly.
    """
    # Clear existing data
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    
    # Load fresh sample data
    load_documents(SAMPLE_DOCS)
    yield
    
    # Cleanup after test
    collection.delete(ids=[doc["id"] for doc in SAMPLE_DOCS])


def test_answer_question_returns_dict():
    """RAG pipeline returns a properly structured response"""
    result = answer_question("What is Python?")
    
    assert isinstance(result, dict)
    assert "answer" in result
    assert "contexts" in result
    assert "question" in result
    assert "latency_seconds" in result


def test_answer_is_non_empty():
    """LLM always returns a non-empty answer"""
    result = answer_question("What is pytest?")
    
    assert isinstance(result["answer"], str)
    assert len(result["answer"].strip()) > 0


def test_contexts_are_retrieved():
    """RAG retrieves the configured number of context chunks"""
    result = answer_question("What is ChromaDB?")
    
    assert isinstance(result["contexts"], list)
    assert len(result["contexts"]) > 0


def test_latency_is_recorded():
    """Response includes valid latency measurement"""
    result = answer_question("What is Python?")
    
    assert result["latency_seconds"] > 0
    assert result["latency_seconds"] < 30  # sanity check


def test_token_counts_present():
    """Response includes token usage metadata"""
    result = answer_question("What is pytest?")
    
    assert result["prompt_tokens"] > 0
    assert result["completion_tokens"] > 0