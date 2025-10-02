import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any
import os 
from llama_index.llms.openai import OpenAI
from llama_index.core import SimpleDirectoryReader, Settings, VectorStoreIndex, StorageContext

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
 

from .algoritm import run_query
from .index_loader import load_rag_system


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    domain: str = None  # Optional: force specific domain
    extras: dict = {}

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    domains_used: list[str]
    latency_ms: int
    retrieval_stats: dict = {}

class ModelConfig:
    """Model configuration constants"""
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4000"))
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cpu")


# NEW Pydantic models for enhanced format
class Message(BaseModel):
    role: str
    content: str

class UserPrefs(BaseModel):
    locale: Optional[str] = None
    citations: Optional[str] = None
    jurisdiction: Optional[str] = None

class EnhancedQueryRequest(BaseModel):
    thread_id: Optional[str] = None
    user_id: Optional[str] = None
    system_prompt: Optional[str] = None
    summary: Optional[str] = None
    last_messages: Optional[List[Message]] = None
    top_k: int = 8
    user_prefs: Optional[UserPrefs] = None
    retrieval_scope: Optional[List[str]] = None
    notes: Optional[str] = None
    constraints: Optional[List[str]] = None
    user_facts: Optional[List[str]] = None

class MetaInfo(BaseModel):
    sources: List[str]
    domains_used: List[str]
    latency_ms: int

class EnhancedQueryResponse(BaseModel):
    role: str = "assistant"
    content: str
    meta: MetaInfo



# Global variable to track if RAG system is ready
rag_ready = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup and shutdown events for the FastAPI app.
    This loads the entire RAG system ONCE at startup.
    """
    global rag_ready
    
    # STARTUP: Load RAG system once
    logger.info("🚀 Starting up: Loading domain-aware RAG system...")
    try:
        # Load your complete RAG system with all domain indexes
        app.state.rag_system = await load_rag_system()
        rag_ready = True
        logger.info("✅ RAG system loaded successfully and ready for queries!")
        logger.info(f"📊 Loaded {len(app.state.rag_system.domain_indexes)} domain indexes")
    except Exception as e:
        logger.error(f"❌ Failed to load RAG system: {e}")
        raise e
    
    yield  # App runs here
    
    # SHUTDOWN: Clean up resources
    logger.info("🛑 Shutting down...")
    rag_ready = False

# Create FastAPI app with lifespan
app = FastAPI(
    title="Domain-Aware RAG API",
    description="FastAPI service with hybrid search across multiple domains",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health")
async def health_check():
    """Basic health check - is the app running?"""
    return {"status": "healthy", "message": "API is running"}

@app.get("/ready")
async def readiness_check():
    """Readiness check - is the RAG system loaded and ready?"""
    if rag_ready and hasattr(app.state, 'rag_system'):
        return {
            "status": "ready", 
            "message": "RAG system loaded, ready for queries",
            "domains_loaded": len(app.state.rag_system.domain_indexes),
            "models_loaded": {
                "llm": app.state.rag_system.llm is not None,
                "embeddings": app.state.rag_system.embed_model is not None,
                "reranker": app.state.rag_system.reranker is not None,
                "intent_classifier": app.state.rag_system.intent_classifier is not None
            }
        }
    else:
        raise HTTPException(status_code=503, detail="RAG system not ready")

@app.get("/domains")
async def list_domains(app_request: Request):
    """List all available domains and their status"""
    if not rag_ready or not hasattr(app_request.app.state, 'rag_system'):
        raise HTTPException(status_code=503, detail="RAG system not ready")
    
    rag_system = app_request.app.state.rag_system
    domains_info = {}
    
    for domain_key, domain in rag_system.domain_config.domains.items():
        domains_info[domain_key] = {
            "name": domain.name,
            "description": domain.description,
            "enabled": domain.enabled,
            "priority": domain.priority,
            "index_loaded": domain_key in rag_system.domain_indexes,
            "keywords": domain.keywords[:5],  # First 5 keywords
            "example_queries": domain.examples[:2]  # First 2 examples
        }
    
    return {"domains": domains_info, "total_loaded": len(rag_system.domain_indexes)}

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest, app_request: Request):
    """
    Main query endpoint. Uses the pre-loaded RAG system from app.state.
    Safe for concurrent requests since we only READ from the indexes.
    """
    if not rag_ready or not hasattr(app_request.app.state, 'rag_system'):
        raise HTTPException(status_code=503, detail="RAG system not ready")
    
    start_time = time.time()
    #xxx
    try:
        # Get the pre-loaded RAG system (no reloading!)
        rag_system = app_request.app.state.rag_system
        
        # Run your algorithm in a thread pool for blocking operations
        # This keeps the async event loop free for other requests
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,  # Uses default ThreadPoolExecutor
            run_query,
            rag_system,
            request.query,
            request.top_k,
            request.domain,
            request.extras
        )
        
        # Calculate latency
        latency_ms = int((time.time() - start_time) * 1000)
        
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            domains_used=result["domains_used"],
            latency_ms=latency_ms,
            retrieval_stats=result.get("retrieval_stats", {})
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")


def _coerce_messages(msgs):
    """
    Accepts a list of dicts or Pydantic models with fields {role, content}.
    Returns a clean list of {'role': str, 'content': str} with Nones filtered out.
    """
    out = []
    if not msgs:
        return out
    for m in msgs:
        if isinstance(m, dict):
            role = m.get("role")
            content = m.get("content")
        else:
            role = getattr(m, "role", None)
            content = getattr(m, "content", None)
        if role and content:
            out.append({"role": str(role), "content": str(content)})
    return out


@app.post("/chat", response_model=EnhancedQueryResponse)
async def enhanced_query_endpoint(request: EnhancedQueryRequest, app_request: Request):
    """
    Enhanced chat endpoint that accepts thread context and user preferences.
    Gracefully handles missing parameters without crashing.
    """
    if not rag_ready or not hasattr(app_request.app.state, 'rag_system'):
        raise HTTPException(status_code=503, detail="RAG system not ready")
    
    start_time = time.time()
    
    # Log received parameters (info level)
    logger.info(f"📝 Chat request received:")
    if request.thread_id:
        logger.info(f"  - Thread ID: {request.thread_id}")
    else:
        logger.info(f"  - Thread ID: not provided")
    
    if request.user_id:
        logger.info(f"  - User ID: {request.user_id}")
    else:
        logger.info(f"  - User ID: not provided")
    
    if request.system_prompt:
        logger.info(f"  - System prompt: {request.system_prompt[:50]}...")
    else:
        logger.info(f"  - System prompt: not provided")
    
    if request.summary:
        logger.info(f"  - Summary: {request.summary[:50]}...")
    else:
        logger.info(f"  - Summary: not provided")
    
    # Extract the actual query from last_messages
    query_text = ""
    context_messages = []
    
    if request.last_messages and len(request.last_messages) > 0:
        # Get the last user message as the query
        for msg in reversed(request.last_messages):
            if msg.role == "user":
                query_text = msg.content
                break
        
        # Keep all messages for context


        context_messages = _coerce_messages(getattr(request, "last_messages", None))

# If you need a simple text blob of the earlier turns:
        last_messages_except_last = "; ".join(
            m["content"] for m in context_messages[:-1] if m.get("content")
        )



        
        #context_messages = request.last_messages
        system = request.system_prompt
        summary = request.summary


        #last_messages_except_last = ';'.join(context_messages[:-1])
       # joined_context = " ".join(context_messages)  #list to string
       # querytext_to_rephrase_for_llm = "Rewrite this message in two variations, showing only the rephrased versions one after the other. Output should not be more than 200 words overall, and starts with term 'in other words' . - " + query_text
       # querytext_to_rephrase_for_llm = "You are a query rewriter for retrieval. Given conversation summary and the latest user turn, produce one concise, unambiguous search query (<= 50 words) and up to 2 paraphrases that might retrieve different but relevant results. Keep named entities, dates, jurisdictions. Remove chit-chat and instructions.' . - " + query_text

        logger.info(f"  - Last messages: {len(request.last_messages)} messages")
    else:
        logger.info(f"  - Last messages: not provided")
        raise HTTPException(status_code=400, detail="No query found in last_messages")
    
    if not query_text:
        raise HTTPException(status_code=400, detail="No user query found in last_messages")
    
    logger.info(f"  - Query: {query_text[:100]}...")
    logger.info(f"  - Top K: {request.top_k}")
    
    # Log optional parameters
    if request.retrieval_scope:
        logger.info(f"  - Retrieval scope: {request.retrieval_scope}")
    else:
        logger.info(f"  - Retrieval scope: not provided")
    
    if request.user_prefs:
        prefs_info = []
        if request.user_prefs.locale:
            prefs_info.append(f"locale={request.user_prefs.locale}")
        if request.user_prefs.citations:
            prefs_info.append(f"citations={request.user_prefs.citations}")
        if request.user_prefs.jurisdiction:
            prefs_info.append(f"jurisdiction={request.user_prefs.jurisdiction}")
        if prefs_info:
            logger.info(f"  - User preferences: {', '.join(prefs_info)}")
        else:
            logger.info(f"  - User preferences: empty")
    else:
        logger.info(f"  - User preferences: not provided")
    
    if request.notes:
        logger.info(f"  - Notes: {request.notes[:50]}...")
    else:
        logger.info(f"  - Notes: not provided")
    
    if request.constraints:
        logger.info(f"  - Constraints: {len(request.constraints)} constraints")
    else:
        logger.info(f"  - Constraints: not provided")
    
    if request.user_facts:
        logger.info(f"  - User facts: {len(request.user_facts)} facts")
    else:
        logger.info(f"  - User facts: not provided")
    
    try:
        # Get the pre-loaded RAG system
        rag_system = app_request.app.state.rag_system
        
        # Prepare extras dict with all enhanced context
        extras = {
            "thread_id": request.thread_id,
            "user_id": request.user_id,
            "system_prompt": request.system_prompt,
            "summary": request.summary,
            #"context_messages": [{"role": msg.role, "content": msg.content} for msg in context_messages] if context_messages else None,
            "user_prefs": request.user_prefs.dict() if request.user_prefs else None,
            "notes": request.notes,
            "constraints": request.constraints,
            "user_facts": request.user_facts
        }
        
        # Filter out None values to keep extras clean
        extras = {k: v for k, v in extras.items() if v is not None}
        
        # Determine domain from retrieval_scope if provided
        domain = None
        if request.retrieval_scope and len(request.retrieval_scope) > 0:
            # Use first domain in scope as primary domain
            domain = request.retrieval_scope[0]
        

                        # Setup LLM
        llm = OpenAI(
            model=ModelConfig.LLM_MODEL,
            temperature=ModelConfig.LLM_TEMPERATURE,
            max_tokens=ModelConfig.LLM_MAX_TOKENS
        )
        Settings.llm = llm


        rewritten_query = llm.complete("You are a query rewriter for retrieval. Given conversation summary and the latest user turn, produce one concise, unambiguous search query (<= 100 words) that might retrieve relevant results. Keep named entities, dates, jurisdictions. Remove chit-chat and instructions.' . - " + summary + last_messages_except_last + query_text)
        #query_text= rewritten_query

        # Run query with enhanced context
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            run_query,
            rag_system,
            query_text,
            #request.top_k,
            domain,
            extras,
            system,
            summary,
            last_messages_except_last,
            rewritten_query.text,
            
        )
        
        # Calculate latency
        latency_ms = int((time.time() - start_time) * 1000)
        
        # Build response in enhanced format
        return EnhancedQueryResponse(
            role="assistant",
            content=result["answer"],
            meta=MetaInfo(
                sources=result["sources"],
                domains_used=result["domains_used"],
                latency_ms=latency_ms
            )
        )
        
    except Exception as e:
        logger.error(f"Error processing enhanced query: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")




@app.get("/")
async def root():
    """Root endpoint with basic info"""
    return {
        "message": "Domain-Aware RAG API with Hybrid Search",
        "endpoints": ["/health", "/ready", "/domains", "/query"],
        "rag_ready": rag_ready,
        "features": [
            "Multi-domain intent classification",
            "Hybrid vector + BM25 search",
            "Cross-encoder reranking",
            "Concurrent request handling"
        ]
    }