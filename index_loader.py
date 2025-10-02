import os
import logging
from typing import Any
import asyncio

logger = logging.getLogger(__name__)

async def load_rag_system() -> Any:
    """
    Loads the complete domain-aware RAG system with all indexes and models.
    This runs ONCE at application startup and the result is stored in app.state.
    
    Returns:
        The loaded EnhancedDomainAwareRAG system with all components ready
    """
    logger.info("Loading complete domain-aware RAG system...")
    
    # Set environment variables if needed
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    
    # Import your RAG system here
    from .rag_system import EnhancedDomainAwareRAG
    
    def _load_rag_system():
        """Load RAG system in thread pool since it involves heavy I/O and model loading"""
        try:
            # Initialize the RAG system
            rag_system = EnhancedDomainAwareRAG(
                base_data_dir=os.getenv("BASE_DATA_DIR", "./alldata")
            )
            
            # Initialize all domain indexes (this is the heavy operation)
            rag_system.initialize_domain_indexes()
            
            logger.info("RAG system initialization complete")
            return rag_system
            
        except Exception as e:
            logger.error(f"Failed to load RAG system: {e}")
            raise e
    
    # Run in thread pool since initialization is CPU/I/O intensive
    loop = asyncio.get_event_loop()
    rag_system = await loop.run_in_executor(None, _load_rag_system)
    
    # Verify the system is properly loaded
    if not rag_system.domain_indexes:
        raise ValueError("No domain indexes were loaded successfully")
    
    logger.info(f"RAG system loaded with {len(rag_system.domain_indexes)} domain indexes")
    return rag_system

# Alternative: Load specific components separately if needed
async def load_vector_index() -> Any:
    """
    Alternative simpler loader for basic vector index only.
    Use this if you want to start with a simpler system.
    """
    backend = os.getenv("VECTOR_BACKEND", "chroma").lower()
    index_path = os.getenv("INDEX_PATH", "./data")
    
    logger.info(f"Loading {backend} index from {index_path}")
    
    if backend == "chroma":
        return await load_chroma_index(index_path)
    else:
        raise ValueError(f"Unsupported vector backend: {backend}")

async def load_chroma_index(index_path: str) -> Any:
    """
    Load ChromaDB collection for simple vector-only setup.
    """
    import asyncio
    
    def _load_chroma():
        try:
            import chromadb
            from chromadb.config import Settings
            
            # Create Chroma client
            client = chromadb.PersistentClient(
                path=index_path,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=False
                )
            )
            
            # Get collection
            collection_name = os.getenv("CHROMA_COLLECTION", "documents")
            collection = client.get_collection(collection_name)
            
            logger.info(f"Chroma collection loaded: {collection.count()} documents")
            
            return {
                "client": client,
                "collection": collection,
                "type": "chroma"
            }
            
        except ImportError:
            raise ImportError("chromadb not installed. Run: pip install chromadb")
        except Exception as e:
            logger.error(f"Failed to load Chroma index: {e}")
            raise e
    
    # Run in thread pool
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _load_chroma)