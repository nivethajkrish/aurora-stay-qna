
# Same retrieval and generation logic that was evaluated in the notebook,
# so the deployed API behaves exactly like the tested system.
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
import re

# Common words that carry no meaning for keyword matching
STOPWORDS = set("""what when where which who how can could should would will does do did is are was were
the and for with from that this have has had you your our about into than then there their they them
any all not but its also may might just like need want i'm am at in on of to a an be or if my me we it""".split())

def retrieve(query: str, k: int = 2, vectorstore=None, fetch_k: int = 30, alpha: float = 0.5) -> list[str]:
    """Hybrid retrieval: semantic search for candidates, then a keyword re-rank.

    The embedding model treats property codes such as ASH-CHI and ASH-BOS as almost the same,
    so a Chicago question could get Boston rows. Re-ranking the top `fetch_k` candidates by
    (cosine similarity + alpha * share of query keywords found in the chunk) brings exact
    matches such as the property code, 'pet' or 'cancel' to the top.
    """
    query_words = {w for w in re.findall(r"[a-z0-9$-]+", query.lower())
                   if w not in STOPWORDS and len(w) > 2}
    candidates = vectorstore.similarity_search_with_score(query, k=fetch_k)

    scored = []
    for doc, distance in candidates:
        cosine = 1 - distance / 2                      # FAISS returns squared L2; vectors are normalised
        chunk_words = set(re.findall(r"[a-z0-9$-]+", doc.page_content.lower()))
        keyword_overlap = len(query_words & chunk_words) / max(1, len(query_words))
        scored.append((cosine + alpha * keyword_overlap, doc))

    # The property matrix is repeated in three documents, so the same row can come back
    # several times. Skip a chunk if its text (without the heading prefix) was already
    # picked, so every one of the k slots carries new information.
    results, seen = [], set()
    for _, doc in sorted(scored, key=lambda x: -x[0]):
        body = " ".join(doc.page_content.split("\n", 1)[-1].split()).lower()
        if body in seen:
            continue
        seen.add(body)
        results.append(doc)
        if len(results) == k:
            break

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with the retrieved context
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Use ONLY the Retrieved Policy Information. Do not use outside knowledge or make assumptions.
    2. If the query names a property (e.g., ASH-CHI Loop), use only rules for that property or rules stated as applying to all properties.
    3. Combine information from all relevant chunks; include every applicable amount, time, deadline, condition and exception.
    4. Quote figures (fees, times, days, percentages) exactly as written in the context.
    5. If the context only partially answers the query, answer that part and state clearly what is not covered.
    6. Table rows are written as "Column: value" pairs; read the value for the property named in the query.
    7. Only if NONE of the retrieved chunks is relevant, reply: "The available policy documents do not contain this information. Please check the live property profile or escalate to the manager on duty." Do not add general advice or common hotel practice in that case. If some chunks are relevant, answer from them instead.
    8. Be concise: 2-6 sentences or short bullets. Start with the direct answer to every part of the question (exact times, fees, yes/no).
    9. End with "Source(s):" listing the document name(s) used.
    """  # Enter your own rules for how the LLM should generate the answer

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 5,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
