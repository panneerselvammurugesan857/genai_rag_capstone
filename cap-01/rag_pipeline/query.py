"""Simple query helper that retrieves top-k chunks and constructs a prompt.

This module provides a minimal function to query a Chroma collection. Replace
the LLM call with a real call to OpenAI in production code.
"""

from typing import Dict, Any, List
import os
from pydantic import ValidationError
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from models.schemas import RAGResponse


def build_prompt(retrieved: List[Dict[str, Any]]) -> str:
    ctx = "\n\n".join([f"Source: {r.get('source')}\n{r.get('page_content')}" for r in retrieved])
    return ctx


def generate_answer_with_llm(question:str,ctx: str, temperature: float = 0.7, max_tokens: int = 512, model_name: str = "gpt-4o") -> RAGResponse:
    """Generate answer using LangChain/OpenAI with Pydantic output."""
    print("Generating answer with LLM and Pydantic...")
    OPENAI_KEY = os.environ.get("OPENAI_API_KEY")
    if not OPENAI_KEY:
        return "[LLM disabled - set OPENAI_API_KEY to enable live responses]\n" + "Answer: (placeholder)"

    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model_name=model_name, temperature=temperature, api_key=OPENAI_KEY, max_tokens=max_tokens)

    parser = PydanticOutputParser(pydantic_object=RAGResponse)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the user query. Wrap the output in `json` tags\n{format_instructions}"),
        ("human", "{context}\n\n{query}")
    ]).partial(format_instructions=parser.get_format_instructions())


    # Step 4: Invoke the LLM with the prompt
    response = llm.invoke(prompt.format(context=ctx, query=question))
    # Parse the response using the PydanticOutputParser
    try:
        #return str(response)
        parsed = parser.parse(response.content if hasattr(response, "content") else str(response))
        return parsed 
        
    except Exception as e:
        print("Pydantic parsing error:", e)
    return RAGResponse(answer="", citations=[])
    
    
    # Optionally validate with Pydantic
    # validated = pydantic_validate(response)
    # if validated:
    #     return validated.answer
    # else:
    #     return "[Validation failed]"

    def pydantic_validate(output):
        try:
            validated = parser.parse(output)
            return validated
        except ValidationError as e:
            print("Pydantic validation error:", e)
            return None

    


def query_collection(collection, question: str, k: int = 4):
    """Embed the question, retrieve top-k docs and return prompt + generated answer.

    `collection` should be a Chroma collection or an adapter with a `query` method.
    """
    print("Querying collection with question:", question)
    import os

    docs = []
    use_openai = bool(os.environ.get("OPENAI_API_KEY"))
    print("OPENAI_API_KEY found:", use_openai)
    # Try to create a query embedding if OpenAI is enabled
    query_vec = None
    if use_openai:
        try:
            from langchain_openai import OpenAIEmbeddings
            print("Creating query embedding using OpenAIEmbeddings")
            emb = OpenAIEmbeddings(model="text-embedding-3-large")
            if hasattr(emb, "embed_query"):
                print("Using embed_query for question embedding")
                query_vec = emb.embed_query(question)
            else:
                print("Using embed_documents for question embedding")
                query_vec = emb.embed_documents([question])[0]
        except Exception:
            query_vec = None
        print("Query embedding created:", query_vec is not None)    
    # Prefer embedding-based query when available
    try:
        if query_vec is not None:
            res = collection.query(query_embeddings=[query_vec], n_results=k)
        else:
            res = collection.query(query_texts=[question], n_results=k)
        print("ChromaDB query executed.")
        if "documents" in res and len(res["documents"]) > 0:
            for i, d in enumerate(res["documents"][0]):
                src = None
                page = None
                if res.get("metadatas") and len(res.get("metadatas")) > 0:
                    src_meta = res["metadatas"][0]
                    if i < len(src_meta):
                        src = src_meta[i].get("source")
                        page = src_meta[i].get("page")
                docs.append({"source": src, "page": page, "page_content": d})
    except Exception:
        # If the collection doesn't support .query we try a more general interface
        try:
            # some adapters implement get that returns documents
            all_docs = collection.get()
            # naive top-k selection: take first k
            for item in all_docs.get("documents", [])[:k]:
                docs.append({"source": None, "page_content": item})
        except Exception:
            docs = []

    ctx = build_prompt(docs)
    print("Prompt context built with retrieved documents.")
    print("Context length:", len(ctx))
    print(ctx[:500])  # print first 500 chars of context
    response = generate_answer_with_llm(question,ctx, model_name="gpt-4o")
    #print("Answer generated by LLM." + response)
    return {"prompt": ctx, "retrieved": docs, "answer": response}
