#  """
# Refactored RAG system optimized for FastAPI deployment.
# All the heavy initialization happens once, then the system is read-only for queries.
# """


import json
import os 
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

# LlamaIndex imports
from llama_index.core import SimpleDirectoryReader, Settings, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from sentence_transformers import CrossEncoder
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
import logging

# =============================================================================
# CONFIGURATION - MOVED TO CONSTANTS FOR EASY TUNING
# =============================================================================

class SystemConfig:
    """System-level configuration constants"""
    BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "./alldata")
    CHROMA_DB_PREFIX = os.getenv("CHROMA_DB_PREFIX", "./chroma_db_")
    BM25_INDEX_PREFIX = os.getenv("BM25_INDEX_PREFIX", "./bm25_index_")
    LOG_LEVEL = logging._nameToLevel.get(os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    #LOG_LEVEL = getattr(logging, os.getenv("LOG_LEVEL", "INFO"))
    OPENAI_API_KEY_ENV = "OPENAI_API_KEY"

class ModelConfig:
    """Model configuration constants"""
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4000"))
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cpu")

class ProcessingConfig:
    """Document processing configuration constants"""
    CHUNK_SIZE = 400 # int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP = 40 #int(os.getenv("CHUNK_OVERLAP", "50"))
    INITIAL_RETRIEVAL_TOP_K = 5 # int(os.getenv("INITIAL_RETRIEVAL_TOP_K", "50"))
    BM25_TOP_K = 5 # int(os.getenv("BM25_TOP_K", "50"))
    HYBRID_TOTAL_TOP_K = 10 # int(os.getenv("HYBRID_TOTAL_TOP_K", "100"))
    RERANKED_TOP_K = 5 # int(os.getenv("RERANKED_TOP_K", "12"))
    FINAL_RESPONSE_TOP_K = 3 # int(os.getenv("FINAL_RESPONSE_TOP_K", "5"))

class HybridSearchConfig:
    """Hybrid search configuration constants"""
    # VECTOR_SEARCH_WEIGHT = float(os.getenv("VECTOR_SEARCH_WEIGHT", "0.5"))
    # BM25_SEARCH_WEIGHT = float(os.getenv("BM25_SEARCH_WEIGHT", "0.5"))
    VECTOR_SEARCH_WEIGHT = 0.5  # Weight for semantic vector search
    BM25_SEARCH_WEIGHT = 0.5    # Weight for BM25 keyword search

    BM25_K1 = float(os.getenv("BM25_K1", "1.2"))
    BM25_B = float(os.getenv("BM25_B", "0.75"))
    # USE_STEMMING = os.getenv("USE_STEMMING", "False").lower() == "true"
    USE_STEMMING = False
    REMOVE_STOPWORDS = os.getenv("REMOVE_STOPWORDS", "True").lower() == "true"
    MIN_TOKEN_LENGTH = int(os.getenv("MIN_TOKEN_LENGTH", "2"))
    NORMALIZE_SCORES = os.getenv("NORMALIZE_SCORES", "True").lower() == "true"
    # RETRIEVAL_STRATEGY = os.getenv("RETRIEVAL_STRATEGY", "hybrid")
    RETRIEVAL_STRATEGY = "hybrid"
    # USE_RRF = os.getenv("USE_RRF", "False").lower() == "true"
    USE_RRF = True
    # RRF_K = int(os.getenv("RRF_K", "60"))
    RRF_K = 60


class IntentClassificationConfig:
    """Intent classification configuration constants"""
    
    # Classification behavior
    ENABLE_FALLBACK_CLASSIFICATION = True
    DEFAULT_DOMAIN = "not relevant"
    MAX_CLASSIFICATION_RETRIES = 2
    
    # Response parsing
    CLASSIFICATION_RESPONSE_SEPARATORS = [",", ";", "|"]
    MIN_CONFIDENCE_THRESHOLD = 0.0




class DomainConfig:
    
    """Domain-specific configuration constants"""
    DOMAINS = {
        "visa_residency": {
            "name": "Visa & Residency Support",
            "folder": "visa_residency",
            "description": "Visa applications, work permits, residency documents, immigration procedures",
            "keywords": ["visa", "residency", "permit", "immigration", "documents", "passport", "work authorization"],
            "examples": [
                "What documents are required for a work visa?",
                "How long does it take to get residency?",
                "What are the visa requirements for Azerbaijan?"
            ],
            "priority": 1,
            "enabled": True
        },
        "company_registration": {
            "name": "Company Registration",
            "folder": "company_registration",
            "description": "Business registration, company formation, legal entity setup, licenses",
            "keywords": ["company", "business", "registration", "license", "legal entity", "LLC", "incorporation"],
            "examples": [
                "How to register a company in Azerbaijan?",
                "What licenses do I need for my business?",
                "Company formation requirements"
            ],
            "priority": 3,
            "enabled": True
        },
        "bank_account": {
            "name": "Bank Account Opening",
            "folder": "bank_account",
            "description": "Opening bank accounts, banking procedures, financial services setup",
            "keywords": ["bank", "account", "banking", "financial", "deposit", "credit", "payment"],
            "examples": [
                "How to open a bank account?",
                "What documents are needed for banking?",
                "Which banks are available for foreigners?"
            ],
            "priority": 4,
            "enabled": True
        },
        "housing_family": {
            "name": "Housing & Family Services",
            "folder": "housing_family",
            "description": "Housing, accommodation, family services, schools, healthcare for families",
            "keywords": ["housing", "accommodation", "family", "school", "education", "children", "spouse"],
            "examples": [
                "How to find housing in Baku?",
                "What schools are available for expat children?",
                "Family visa requirements"
            ],
            "priority": 5,
            "enabled": True
        },
        "tax_legal": {
            "name": "Tax & Legal Guidance",
            "folder": "tax_legal",
            "description": "Tax obligations, legal requirements, compliance, regulations",
            "keywords": ["tax", "legal", "compliance", "regulations", "obligations", "law", "attorney"],
            "examples": [
                "What are the tax obligations for expats?",
                "Legal requirements for foreign workers",
                "Tax filing procedures"
            ],
            "priority": 2,
            "enabled": True
        },
        "integration_lifestyle": {
            "name": "Integration & Lifestyle Tools",
            "folder": "integration_lifestyle",
            "description": "Cultural integration, lifestyle, social activities, language learning",
            "keywords": ["culture", "lifestyle", "integration", "language", "social", "activities", "community"],
            "examples": [
                "How to learn Azerbaijani language?",
                "Cultural customs and traditions",
                "Social activities for expats"
            ],
            "priority": 6,
            "enabled": True
        },
        "health_insurance": {
            "name": "Health Insurance Services",
            "folder": "health_insurance",
            "description": "Health insurance, medical services, healthcare providers, medical procedures",
            "keywords": ["health", "insurance", "medical", "healthcare", "doctor", "hospital", "treatment"],
            "examples": [
                "How to get health insurance?",
                "What medical services are covered?",
                "Finding healthcare providers"
            ],
            "priority": 7,
            "enabled": True
        }
    }
class PromptTemplates:
    """Configurable prompt templates"""
    
    CLASSIFICATION_PROMPT = """You are an expert intent classifier for an Azerbaijan expat services system. 

AVAILABLE DOMAINS:
{domains_text}

INSTRUCTIONS:
1. Analyze the user query carefully for context and intent
2. Determine which domain(s) are most relevant to answer the query
3. You can select multiple domains if the query spans multiple areas
4. Respond with ONLY the domain keys (comma-separated if multiple)
5. If uncertain, select the most likely primary domain
6. Check thoroughly, and if user query is not related to the relocation or information regarding to Azerbaijan, and daily life activities respond with "not relevant" as a domain key.

USER QUERY: "{query}"

RELEVANT DOMAINS (respond with domain keys only or "not relevant"):"""

    DOMAIN_QUERY_PROMPT = """Based on the following information from {domain_name}:

{context}

Question: {query}

Please provide a detailed answer based only on the provided context. Add references, exact and full path web links and citations where possible. If the context doesn't contain enough information, state that clearly."""

    SYNTHESIS_PROMPT = """You are helping synthesize information from multiple relevant domains to answer a user's question comprehensively.

USER QUESTION: {query}

INFORMATION FROM DIFFERENT DOMAINS:
{domain_responses}

INSTRUCTIONS:
1. Create a comprehensive, well-structured answer that combines relevant information from all domains
2. Use clear headings to organize different aspects of the response
3. Avoid repetition between domains
4. If domains have conflicting information, note the differences
5. Provide actionable guidance where possible
6. Keep the response focused on the user's specific question
7. Check thoroughly, and if user query is not related to the relocation or information regarding to Azerbaijan, and daily life activities respond with "not relevant" as a domain key.
8. Add references,exact and full path web links and citations where possible.

COMPREHENSIVE ANSWER:"""
# =============================================================================
# SETUP LOGGING
# =============================================================================

logging.basicConfig(level=SystemConfig.LOG_LEVEL)
logger = logging.getLogger(__name__)

# =============================================================================
# BM25 RETRIEVER CLASS
# =============================================================================

class BM25Retriever:
    """BM25-based keyword retrieval for domain documents"""
    
    def __init__(self):
        self.corpus = []
        self.corpus_ids = []
        self.bm25 = None
        self.stop_words = set(stopwords.words('english')) if HybridSearchConfig.REMOVE_STOPWORDS else set()
        
    def preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for BM25 indexing"""
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = word_tokenize(text)
        
        if HybridSearchConfig.REMOVE_STOPWORDS:
            tokens = [t for t in tokens if t not in self.stop_words and len(t) >= HybridSearchConfig.MIN_TOKEN_LENGTH]
        else:
            tokens = [t for t in tokens if len(t) >= HybridSearchConfig.MIN_TOKEN_LENGTH]
        
        return tokens
    
    def build_index(self, nodes: List[TextNode]):
        """Build BM25 index from nodes"""
        self.corpus = []
        self.corpus_ids = []
        
        for node in nodes:
            processed_text = self.preprocess_text(node.get_content())
            self.corpus.append(processed_text)
            self.corpus_ids.append(node.node_id)
        
        self.bm25 = BM25Okapi(
            self.corpus, 
            k1=HybridSearchConfig.BM25_K1, 
            b=HybridSearchConfig.BM25_B
        )
        
    def retrieve(self, query: str, top_k: int = ProcessingConfig.BM25_TOP_K) -> List[Tuple[str, float]]:
        """Retrieve top-k documents using BM25"""
        if not self.bm25:
            return []
        
        processed_query = self.preprocess_text(query)
        scores = self.bm25.get_scores(processed_query)
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.corpus_ids[idx], float(scores[idx])))
        
        return results

# =============================================================================
# HYBRID RETRIEVER CLASS
# =============================================================================

class HybridRetriever:
    """Combines vector and BM25 retrieval for hybrid search"""
    
    def __init__(self, vector_index: VectorStoreIndex, bm25_retriever: BM25Retriever):
        self.vector_index = vector_index
        self.bm25_retriever = bm25_retriever
        self.node_dict = {}
        
    def set_node_dict(self, nodes: List[TextNode]):
        """Store nodes in dictionary for quick access"""
        self.node_dict = {node.node_id: node for node in nodes}
    
    def normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to [0, 1] range"""
        if not scores:
            return []
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        return [(s - min_score) / (max_score - min_score) for s in scores]
    

    def reciprocal_rank_fusion(self, rankings: List[List[Tuple[str, float]]], k: int = 60) -> List[Tuple[str, float]]:
        """Combine rankings using Reciprocal Rank Fusion"""
        rrf_scores = {}
        
        for ranking in rankings:
            for rank, (node_id, _) in enumerate(ranking):
                if node_id not in rrf_scores:
                    rrf_scores[node_id] = 0
                rrf_scores[node_id] += 1 / (k + rank + 1)
        
        # Sort by RRF score
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results


    def retrieve(self, query: str, top_k: int = ProcessingConfig.HYBRID_TOTAL_TOP_K) -> List[NodeWithScore]:
        """Perform hybrid retrieval combining vector and BM25 search"""
        print(top_k)

        if HybridSearchConfig.RETRIEVAL_STRATEGY == "vector_only":
            retriever = self.vector_index.as_retriever(similarity_top_k=ProcessingConfig.INITIAL_RETRIEVAL_TOP_K)
            return retriever.retrieve(query)
        
        elif HybridSearchConfig.RETRIEVAL_STRATEGY == "bm25_only":
            bm25_results = self.bm25_retriever.retrieve(query, top_k=ProcessingConfig.BM25_TOP_K)
            nodes_with_scores = []
            for node_id, score in bm25_results:
                if node_id in self.node_dict:
                    nodes_with_scores.append(
                        NodeWithScore(node=self.node_dict[node_id], score=score)
                    )
            return nodes_with_scores
        
        else:  # hybrid
            # Get vector search results
            vector_retriever = self.vector_index.as_retriever(
                similarity_top_k=ProcessingConfig.INITIAL_RETRIEVAL_TOP_K
            )
            vector_results = vector_retriever.retrieve(query)
            vector_scores = [(r.node.node_id, r.score) for r in vector_results]
            
            # Get BM25 results
            bm25_results = self.bm25_retriever.retrieve(
                query, 
                top_k=ProcessingConfig.BM25_TOP_K
            )
            
            score_dict = {}
            if HybridSearchConfig.USE_RRF:
                # Use Reciprocal Rank Fusion
                combined_results = self.reciprocal_rank_fusion(
                    [vector_scores, bm25_results], 
                    k=HybridSearchConfig.RRF_K
                )
            else:
                # Use weighted combination
                score_dict = {}

 
            if HybridSearchConfig.NORMALIZE_SCORES:
                if vector_scores:
                    vector_values = [s for _, s in vector_scores]
                    normalized_vector = self.normalize_scores(vector_values)
                    vector_scores = [(id, norm_score) for (id, _), norm_score in zip(vector_scores, normalized_vector)]
                
                if bm25_results:
                    bm25_values = [s for _, s in bm25_results]
                    normalized_bm25 = self.normalize_scores(bm25_values)
                    bm25_results = [(id, norm_score) for (id, _), norm_score in zip(bm25_results, normalized_bm25)]
            
            # Combine vector scores
            for node_id, score in vector_scores:
                score_dict[node_id] = score * HybridSearchConfig.VECTOR_SEARCH_WEIGHT
            
            # Add BM25 scores
            for node_id, score in bm25_results:
                if node_id in score_dict:
                    score_dict[node_id] += score * HybridSearchConfig.BM25_SEARCH_WEIGHT
                else:
                    score_dict[node_id] = score * HybridSearchConfig.BM25_SEARCH_WEIGHT
            
            # Sort by combined score
            combined_results = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
            
            # Convert to NodeWithScore objects
            nodes_with_scores = []
            for node_id, score in combined_results[:ProcessingConfig.HYBRID_TOTAL_TOP_K]:
                if node_id in self.node_dict:
                    nodes_with_scores.append(
                        NodeWithScore(node=self.node_dict[node_id], score=score)
                    )
            
            return nodes_with_scores

# =============================================================================
# DOMAIN CONFIGURATION
# =============================================================================

@dataclass
class Domain:
    """Domain configuration for intent classification"""
    name: str
    folder_path: str
    description: str
    keywords: List[str]
    examples: List[str]
    priority: int
    enabled: bool

class ConfigurableDomainConfig:
    """Configuration for all supported domains"""
    
    def __init__(self, base_data_dir: str = SystemConfig.BASE_DATA_DIR):
        self.base_data_dir = base_data_dir
        self.domains = {}
        
        for domain_key, domain_config in DomainConfig.DOMAINS.items():
            if domain_config["enabled"]:
                self.domains[domain_key] = Domain(
                    name=domain_config["name"],
                    folder_path=os.path.join(base_data_dir, domain_config["folder"]),
                    description=domain_config["description"],
                    keywords=domain_config["keywords"],
                    examples=domain_config["examples"],
                    priority=domain_config["priority"],
                    enabled=domain_config["enabled"]
                )

# =============================================================================
# LLM-BASED INTENT CLASSIFIER
# =============================================================================

class ConfigurableLLMIntentClassifier:
    """Advanced intent classifier using configurable LLM"""
    
    def __init__(self, llm, domain_config: ConfigurableDomainConfig):
        self.llm = llm
        self.domain_config = domain_config
        
 

    def classify_intent(self, query: str) -> List[str]:
        """Classify user intent and return relevant domain(s)"""
        classification_prompt = self._create_classification_prompt(query)
        
        for attempt in range(IntentClassificationConfig.MAX_CLASSIFICATION_RETRIES):
            try:
                print("Intent Classification determination from rag_system.py line 516")

                response = self.llm.complete(classification_prompt)
                relevant_domains = self._parse_classification_response(str(response))
                
                logger.info(f"Query: '{query[:50]}...' -> Domains: {relevant_domains} (Attempt {attempt + 1})")
                
                return relevant_domains
                
            except Exception as e:
                logger.error(f"Intent classification attempt {attempt + 1} failed: {e}")
                if attempt == IntentClassificationConfig.MAX_CLASSIFICATION_RETRIES - 1:
                    if IntentClassificationConfig.ENABLE_FALLBACK_CLASSIFICATION:
                        return self._fallback_keyword_classification(query)
                    else:
                        return [IntentClassificationConfig.DEFAULT_DOMAIN]
        
        return [IntentClassificationConfig.DEFAULT_DOMAIN]


    def _create_classification_prompt(self, query: str) -> str:
        """Create a detailed prompt for domain classification"""
        domain_descriptions = []
        for key, domain in self.domain_config.domains.items():
            examples_text = "\n".join([f"    - {ex}" for ex in domain.examples])
            domain_descriptions.append(f"""
{key}: {domain.name}
  Description: {domain.description}
  Example queries:
{examples_text}""")
        
        domains_text = "\n".join(domain_descriptions)

        return PromptTemplates.CLASSIFICATION_PROMPT.format(
            domains_text=domains_text,
            query=query
        )
#         return f"""You are an expert intent classifier for an Azerbaijan expat services system. 

 

    def _parse_classification_response(self, response: str) -> List[str]:
        """Parse LLM response to extract domain keys"""
        response = response.strip().lower()
        relevant_domains = []
        
        for domain_key in self.domain_config.domains.keys():
            if domain_key in response:
                relevant_domains.append(domain_key)
        
        if not relevant_domains:
            for separator in IntentClassificationConfig.CLASSIFICATION_RESPONSE_SEPARATORS:
                parts = [part.strip() for part in response.split(separator)]
                for part in parts:
                    for domain_key in self.domain_config.domains.keys():
                        if part in domain_key or domain_key in part:
                            relevant_domains.append(domain_key)
                            break
                if relevant_domains:
                    break
        
        if not relevant_domains:
            relevant_domains = [IntentClassificationConfig.DEFAULT_DOMAIN]
        
        return list(set(relevant_domains))


  

    def _fallback_keyword_classification(self, query: str) -> List[str]:
        """Fallback keyword-based classification"""
        query_lower = query.lower()
        relevant_domains = []
        
        for domain_key, domain in self.domain_config.domains.items():
            for keyword in domain.keywords:
                if keyword in query_lower:
                    relevant_domains.append(domain_key)
                    break
        
        if not relevant_domains:
            relevant_domains = [IntentClassificationConfig.DEFAULT_DOMAIN]
        
        return relevant_domains
# =============================================================================
# ENHANCED DOMAIN-AWARE RAG SYSTEM
# =============================================================================

class EnhancedDomainAwareRAG:
    """
    RAG system optimized for FastAPI deployment.
    Heavy initialization happens once, then read-only operations for queries.
    """
    
    def __init__(self, base_data_dir: str = SystemConfig.BASE_DATA_DIR):
        self.base_data_dir = base_data_dir
        self.domain_config = ConfigurableDomainConfig(base_data_dir)
        self.domain_indexes = {}
        self.domain_bm25_retrievers = {}
        self.domain_hybrid_retrievers = {}
        self.domain_nodes = {}
        self.intent_classifier = None
        self.reranker = None
        self.llm = None
        self.embed_model = None
        
        self._setup_models()
        
    def _setup_models(self):
        """Setup LLM, embeddings, and reranker"""
        logger.info("Setting up enhanced models with BM25 support...")
        
        # Setup LLM
        self.llm = OpenAI(
            model=ModelConfig.LLM_MODEL,
            temperature=ModelConfig.LLM_TEMPERATURE,
            max_tokens=ModelConfig.LLM_MAX_TOKENS
        )
        Settings.llm = self.llm
        
        # Setup embeddings
        self.embed_model = OpenAIEmbedding(model=ModelConfig.EMBEDDING_MODEL)
        Settings.embed_model = self.embed_model
        
        # Setup reranker
        try:
            self.reranker = CrossEncoder(ModelConfig.RERANKER_MODEL)
            try:
                self.reranker.model.to(ModelConfig.RERANKER_DEVICE)
                print(f"✅ Reranker loaded on {ModelConfig.RERANKER_DEVICE}")
            except:
                self.reranker.model.to(ModelConfig.RERANKER_FALLBACK_DEVICE)
                print(f"✅ Reranker loaded on {ModelConfig.RERANKER_FALLBACK_DEVICE} (fallback)")
        except Exception as e:
            print(f"⚠️ Reranker failed: {e}")
            self.reranker = None
  
        # Setup intent classifier
        self.intent_classifier = ConfigurableLLMIntentClassifier(self.llm, self.domain_config)
        logger.info("Enhanced models setup complete with hybrid search support")
    
    def initialize_domain_indexes(self):
        """Initialize vector and BM25 indexes for each domain"""
        print("🗂️ Initializing domain-specific hybrid indexes...")
        print(f"📊 Hybrid Search Configuration:")
        print(f"   - Strategy: {HybridSearchConfig.RETRIEVAL_STRATEGY}")
        print(f"   - Vector Weight: {HybridSearchConfig.VECTOR_SEARCH_WEIGHT}")
        print(f"   - BM25 Weight: {HybridSearchConfig.BM25_SEARCH_WEIGHT}")
        print(f"   - Use RRF: {HybridSearchConfig.USE_RRF}")
        
        for domain_key, domain in self.domain_config.domains.items():
            print(f"\n📁 Processing domain: {domain.name}")
            
            if not os.path.exists(domain.folder_path):
                print(f"⚠️ Folder not found: {domain.folder_path}")
                continue
            
            try:
                documents = SimpleDirectoryReader(
                    domain.folder_path, 
                    recursive=True
                ).load_data()
                
                if not documents:
                    print(f"⚠️ No documents found in {domain.folder_path}")
                    continue
                
                print(f"📄 Loaded {len(documents)} documents")
                
                # Create nodes
                node_parser = SentenceSplitter(
                    chunk_size=ProcessingConfig.CHUNK_SIZE,
                    chunk_overlap=ProcessingConfig.CHUNK_OVERLAP
                )
                nodes = node_parser.get_nodes_from_documents(documents)
                print(f"✂️ Created {len(nodes)} chunks")
                
                # Store nodes for this domain
                self.domain_nodes[domain_key] = nodes
                
                # Setup ChromaDB for vector index
                chroma_db_path = f"{SystemConfig.CHROMA_DB_PREFIX}{domain_key}"
                collection_name = f"{domain_key}_collection"
                
                chroma_client = chromadb.PersistentClient(path=chroma_db_path)
                
                try:
                    chroma_collection = chroma_client.get_collection(collection_name)
                    print("✅ Loaded existing ChromaDB collection")
                except:
                    chroma_collection = chroma_client.create_collection(
                        name=collection_name,
                        metadata={"domain": domain.name, "priority": domain.priority}
                    )
                    print("🔍 Created new ChromaDB collection")
                
                vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
                storage_context = StorageContext.from_defaults(vector_store=vector_store)
                
                if len(nodes) > 0:
                    # Create vector index
                    vector_index = VectorStoreIndex(nodes, storage_context=storage_context)
                    self.domain_indexes[domain_key] = vector_index
                    
                    # Create BM25 retriever
                    bm25_retriever = BM25Retriever()
                    bm25_retriever.build_index(nodes)
                    self.domain_bm25_retrievers[domain_key] = bm25_retriever
                    
                    # Create hybrid retriever
                    hybrid_retriever = HybridRetriever(vector_index, bm25_retriever)
                    hybrid_retriever.set_node_dict(nodes)
                    self.domain_hybrid_retrievers[domain_key] = hybrid_retriever
                    
                    print(f"✅ Hybrid index created for {domain.name}")
                    print(f"   - Vector index: {len(nodes)} chunks")
                    print(f"   - BM25 index: {len(bm25_retriever.corpus)} documents")
                
            except Exception as e:
                print(f"❌ Failed to create index for {domain.name}: {e}")
        
        print(f"\n🎯 Successfully initialized {len(self.domain_indexes)} domain hybrid indexes")



    def get_retrieval_stats(self, domain_key: str, query: str) -> Dict[str, Any]:
        """Get detailed statistics about retrieval performance"""
        stats = {
            "domain": domain_key,
            "query": query,
            "strategy": HybridSearchConfig.RETRIEVAL_STRATEGY,
            "vector_weight": HybridSearchConfig.VECTOR_SEARCH_WEIGHT,
            "bm25_weight": HybridSearchConfig.BM25_SEARCH_WEIGHT
        }
        
        if domain_key not in self.domain_hybrid_retrievers:
            return stats
        
        hybrid_retriever = self.domain_hybrid_retrievers[domain_key]
        
        try:
            # Get vector search results
            vector_retriever = hybrid_retriever.vector_index.as_retriever(
                similarity_top_k=ProcessingConfig.INITIAL_RETRIEVAL_TOP_K
            )
            vector_results = vector_retriever.retrieve(query)
            
            # Get BM25 results
            bm25_results = hybrid_retriever.bm25_retriever.retrieve(
                query, 
                top_k=ProcessingConfig.BM25_TOP_K
            )
            
            # Get hybrid results
            hybrid_results = hybrid_retriever.retrieve(
                query, 
                top_k=ProcessingConfig.HYBRID_TOTAL_TOP_K
            )
            
            stats.update({
                "vector_results_count": len(vector_results),
                "bm25_results_count": len(bm25_results),
                "hybrid_results_count": len(hybrid_results),
                "vector_top_score": vector_results[0].score if vector_results else 0,
                "bm25_top_score": bm25_results[0][1] if bm25_results else 0,
                "hybrid_top_score": hybrid_results[0].score if hybrid_results else 0
            })
            
            # Calculate overlap
            vector_ids = set(r.node.node_id for r in vector_results)
            bm25_ids = set(r[0] for r in bm25_results)
            overlap = vector_ids.intersection(bm25_ids)
            
            stats["overlap_count"] = len(overlap)
            stats["overlap_percentage"] = len(overlap) / max(len(vector_ids), len(bm25_ids)) * 100 if vector_ids or bm25_ids else 0
            
        except Exception as e:
            logger.error(f"Error getting retrieval stats: {e}")
            stats["error"] = str(e)
        
        return stats