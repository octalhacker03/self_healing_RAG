import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import json
from google import genai
from pydantic import BaseModel, Field
import streamlit as st
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from langgraph_agent.document_loader import load_document
from dotenv import load_dotenv
load_dotenv()


# Function to embed documents
def embed_docs(text):

    # Embedding Model
    """
    Embeds a list of documents into a Qdrant vector store.

    Args:
        text (list[str]): A list of documents to embed.

    Returns:
        None
    """
    encoder_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model = TextEmbedding(model_name=encoder_name)

    # Creating vector store
    vector_store = list(
        embedding_model.embed(text) )

    # Qdrant Client
    client = QdrantClient(":memory:")

    # Creating a collection
    if not client.collection_exists("test_collection"):
        client.create_collection(
            collection_name="test_collection",
            vectors_config={
                "embedding": VectorParams(
                    size=client.get_embedding_size("sentence-transformers/all-MiniLM-L6-v2"), 
                    distance=Distance.COSINE)
            }
        )

    # Upload data to Qdrant
    client.upload_points(
        collection_name="test_collection",
        points=[
            PointStruct(
                id=idx, 
                payload={"description": description}, 
                vector={"embedding": vector}
            )
            for idx, (description, vector) in enumerate(
                zip(text, vector_store)
            )
        ],
    )

    st.caption("🔢 | Embedding done!")
    st.caption(f'➡️ | There are {client.get_collection("test_collection").points_count} points in the collection')

    return client


## Function to get documents from Qdrant
def get_doc_answer(docs, query: str, k: int = 2) -> list[str]:
    """
    Retrieves k documents from Qdrant based on query.

    Args:
    docs (list): List of documents to search in.
    query (str): The query to search for.
    k (int): The number of documents to retrieve. Defaults to 2.

    Returns:
    list[str]: A list of k document descriptions.
    """
    st.caption(":black_circle: | Retrieving nodes")

    # Embedding Model
    encoder_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model = TextEmbedding(model_name=encoder_name)

    # Embedd Query
    query_embedded = list(embedding_model.query_embed(query))[0]

    client=docs
    # Retrieve data
    initial_retrieval = client.query_points(
    collection_name="test_collection",
    using="embedding",
    query=query_embedded,
    with_payload=True,
    limit=k)

    description_hits = []
    for i, hit in enumerate(initial_retrieval.points):
        # print(f'Result number {i+1} is \n"{hit.payload["description"]}\"')
        description_hits.append(hit.payload["description"])

    return description_hits


def rerank(query, retrieved_docs):

    # Create Reranker
    reranker = TextCrossEncoder(model_name='jinaai/jina-reranker-v2-base-multilingual')
    
    # Return scores between query and each document
    new_scores = list(
    reranker.rerank(query, retrieved_docs)
    )  
    
    # Sort them in order of relevance defined by reranker
    ranking = [ (i, score) for i, score in enumerate(new_scores) ]
    ranking.sort(
        key=lambda x: x[1], reverse=True
    )  

    # Print reranked results
    description_hits = []
    for i, rank in enumerate(ranking):
        # print(f'''Reranked result number {i+1} is \"{retrieved_docs[rank[0]]}\"''')
        description_hits.append(retrieved_docs[rank[0]])

    return description_hits


# LLM-as-a-Judge Prompt
llm_judge_prompt = """
You are an expert evaluator of Retrieval-Augmented Generation systems.

User question:
{query}

Retrieved documents:
{retrieved_docs}

Generated answer:
{answer}

Evaluate the answer using the retrieved documents.

Answer the following in JSON:
{{
  "relevant_docs": true | false,
  "sufficient_context": true | false,
  "score": number between 0 and 1
}}

Guidelines:
- relevant_docs = false if documents do not address the user question
- sufficient_context = false if documents are related but incomplete
- score should reflect overall answer quality and faithfulness
"""

class LLMJudgeResult(BaseModel):
    relevant_docs: bool = Field(description="true if retrieved documents address the user question, false otherwise")
    sufficient_context: bool = Field(description="true if retrieved documents are complete, false if related but incomplete")
    score: float = Field(description="number between 0 and 1 reflecting overall answer quality and faithfulness")

# Function LLM-as-a-Judge
def llm_judge(query, retrieved_docs, answer):
    """
    Evaluate the answer using the retrieved documents.

    Args:
        query (str): The user query.
        retrieved_docs (list[str]): The retrieved documents.
        answer (str): The generated answer.

    Returns:
        dict: A dictionary containing the evaluation results.
    """
    prompt = llm_judge_prompt.format(query=query, retrieved_docs=retrieved_docs, answer=answer)
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    
    import time
    models_to_try = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash-lite"]
    
    for attempt in range(3):
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": LLMJudgeResult,
                    }
                )
                print(f"LLM Judge succeeded using model: {model_name}")
                return json.loads(response.text)
            except Exception as e:
                print(f"LLM Judge error with model {model_name}: {str(e)}")
                continue
                
        if attempt < 2:
            time.sleep(1.5)
            st.caption(f"⚠️ Model endpoints busy. Retrying scoring (attempt {attempt + 2}/3)...")
            
    raise Exception("Google API endpoints are currently unavailable due to high demand.")


if __name__ == "__main__":
    
    query= "What is A/B testing?"

    embedded_docs = embed_docs()

    retrieved_docs = get_doc_answer(docs=embedded_docs, query=query, k=5)
    
    print('\n ---')
    print('Reranking results...\n')

    final_docs = rerank(query=query, retrieved_docs=retrieved_docs)
    print('\n Final Docs---')
    print(final_docs)

    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Use the following documents to answer the user question: " + str(final_docs) + "\n\nUser Question: " + query + "\n\nIf the answer cannot be found in the documents, respond with 'I didn't find any relevant documents.'"
    )

    print("LLM Answer:")
    print(response.text, "\n")

    print("LLM Judge:")
    print(llm_judge(query=query, 
              retrieved_docs=final_docs, 
              answer=response.text))