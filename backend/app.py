
# Import necessary libraries
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import RAG utility functions
from rag_utils import retrieve, rag


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"
MAX_K = 20  # upper limit on chunks per request, to keep the prompt and response small


# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")


# ---------------------------------------------------------
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Request validation
# ---------------------------------------------------------

def parse_request(need_llm_params=False):
    """
    Reads the JSON body and checks it before any work is done.
    Raises ValueError with a clear message if the input is invalid,
    which the endpoints turn into a 400 Bad Request.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Request body must be JSON, e.g. {\"query\": \"...\", \"k\": 5}")

    query = data.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("'query' is required and must be a non-empty string")

    k = data.get("k", 5)
    if not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"'k' must be a whole number between 1 and {MAX_K}")

    params = {"query": query.strip(), "k": k}

    if need_llm_params:
        params["model_name"] = data.get("model_name", "gpt-4o-mini")
        params["temperature"] = float(data.get("temperature", 0.0))
        params["top_p"] = float(data.get("top_p", 1.0))
        params["max_tokens"] = int(data.get("max_tokens", 512))

    return params


# ---------------------------------------------------------
# Error handlers: always reply in JSON, never with an HTML error page
# ---------------------------------------------------------

@rag_api.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@rag_api.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"error": "Method not allowed. Use POST with a JSON body"}), 405


# ---------------------------------------------------------
# Default route
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """
    Handles GET requests to the root URL.
    Also works as a simple health check for the deployment.
    """
    return "Welcome to the Aurora Stay RAG API!"


# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Handles POST requests to /v1/relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3
    }

    Returns the top-k relevant chunks retrieved from
    the vector store.
    Errors: 400 for invalid input, 500 if retrieval fails.
    """

    # Validate the request body
    try:
        params = parse_request()
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400

    # Retrieve relevant chunks
    try:
        chunks = retrieve(
            query=params["query"],
            k=params["k"],
            vectorstore=vectorstore
        )
    except Exception as e:
        return jsonify({"error": f"Retrieval failed: {e}"}), 500

    # Return the retrieved chunks
    return jsonify({
        "query": params["query"],
        "k": params["k"],
        "relevant_chunks": chunks
    })


# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Handles POST requests to /v1/answer_with_relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 5,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns both the generated answer and the relevant
    chunks used to generate the answer.
    Errors: 400 for invalid input, 500 if retrieval or the LLM call fails.
    """

    # Validate the request body
    try:
        params = parse_request(need_llm_params=True)
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400

    # Run the complete RAG pipeline
    try:
        answer, chunks = rag(vectorstore=vectorstore, **params)
    except Exception as e:
        return jsonify({"error": f"RAG pipeline failed: {e}"}), 500

    # Return answer, chunks, and parameters used
    return jsonify({
        **params,
        "relevant_chunks": chunks,
        "answer": answer
    })


# ---------------------------------------------------------
# Answer endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    Handles POST requests to /v1/answer.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 5,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns only the generated answer.
    Errors: 400 for invalid input, 500 if retrieval or the LLM call fails.
    """

    # Validate the request body
    try:
        params = parse_request(need_llm_params=True)
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400

    # Run the complete RAG pipeline
    try:
        generated_answer, _ = rag(vectorstore=vectorstore, **params)
    except Exception as e:
        return jsonify({"error": f"RAG pipeline failed: {e}"}), 500

    # Return only the answer
    return jsonify({
        "answer": generated_answer
    })


# ---------------------------------------------------------
# Run the Flask application
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(debug=True)
