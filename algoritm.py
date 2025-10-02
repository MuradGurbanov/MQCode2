import logging
import time
from typing import Dict, List, Any, Optional
from .rag_system import SystemConfig, ModelConfig, ProcessingConfig
logger = logging.getLogger(__name__)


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


# def run_query(rag_system: Any, user_input_last_message: str="", top_k: int = 9, 
#               force_domain: str = None, extras: Dict = None, systema: str="", summary: str="", last_messages_except_last: str="", user_input: str="") -> Dict:


def run_query(rag_system: Any, user_input_last_message: str="", 
              force_domain: str = None, extras: Dict = None, systema: str="", summary: str="", last_messages_except_last: str="", user_input: str="") -> Dict:
    """
    Your algorithm entry point. This function receives the pre-loaded RAG system
    and processes user queries without reloading any indexes.
    
    Args:
        rag_system: The pre-loaded EnhancedDomainAwareRAG system
        user_input: User's query string
        top_k: Number of top results to return
        force_domain: Optional domain to force (bypasses intent classification)
        extras: Additional parameters from the request
        
    Returns:
        Dict with 'answer', 'sources', 'domains_used', and 'retrieval_stats' keys
    """

 
    if extras is None:
        extras = {}
    
    logger.info(f"Processing query: '{user_input}' with top_k={15}")
     # ========= PASTE YOUR ALGORITHM BELOW =========
    # Your original query method logic goes here
    # Use the pre-loaded rag_system (it contains all indexes and models)
    
    try:
        # If a specific domain is forced, use it; otherwise classify intent
        if force_domain and force_domain in rag_system.domain_config.domains:
            relevant_domains = [force_domain]
            logger.info(f"Forced domain: {force_domain}")
        else:
            # Step 1: Intent classification (using pre-loaded classifier)
            relevant_domains = rag_system.intent_classifier.classify_intent(user_input)
            logger.info(f"Classified domains: {relevant_domains}")
        
        if not relevant_domains:
            return {
                "answer": "I couldn't determine which domain your question relates to. Please be more specific.",
                "sources": [],
                "domains_used": [],
                "retrieval_stats": {}
            }
        
        # Step 2: Query relevant domains with hybrid search (using pre-loaded indexes)
        domain_responses = {}
        retrieval_stats = {}
        
        for domain_key in relevant_domains:
            if domain_key not in rag_system.domain_hybrid_retrievers:
                logger.warning(f"No hybrid index available for domain: {domain_key}")
                continue
            
            domain = rag_system.domain_config.domains[domain_key]
            logger.info(f"Querying {domain.name} with hybrid search...")
            
            try:
                # Use the pre-loaded hybrid retriever
                response = query_domain_hybrid(rag_system, user_input, domain_key, systema, summary, last_messages_except_last)
                if response:
                    domain_responses[domain_key] = {
                        "domain_name": domain.name,
                        "response": response,
                        "priority": domain.priority
                    }
                    
                    # Get retrieval statistics
                    stats = rag_system.get_retrieval_stats(domain_key, user_input)
                    retrieval_stats[domain_key] = stats
                    
                    logger.info(f"Got response from {domain.name}")
                    
            except Exception as e:
                logger.error(f"Error querying {domain.name}: {e}")
        
        # Step 3: Synthesize response
        if not domain_responses:
            return {
                "answer": "I couldn't find relevant information in any domain. Please rephrase your question.",
                "sources": [],
                "domains_used": [],
                "retrieval_stats": {}
            }
        
        final_answer = synthesize_multi_domain_response(rag_system, user_input, domain_responses)
        
        # Extract sources from domain responses
        sources = []
        domains_used = list(domain_responses.keys())
        
        # You can enhance this to extract actual source documents
        for domain_key in domains_used:
            domain_name = domain_responses[domain_key]["domain_name"]
            sources.append(f"{domain_name} knowledge base")
        
        return {
            "answer": final_answer,
            "sources": sources,
            "domains_used": domains_used,
            "retrieval_stats": retrieval_stats
        }
        
    except Exception as e:
        logger.error(f"Algorithm error: {e}")
        return {
            "answer": f"An error occurred while processing your query: {str(e)}",
            "sources": [],
            "domains_used": [],
            "retrieval_stats": {}
        }
    
    # ========= PASTE YOUR ALGORITHM ABOVE =========

def query_domain_hybrid(rag_system: Any, query: str, domain_key: str, system: str, summary: str, last_messages_except_last: str) -> Optional[str]:
    """
    Query a specific domain using hybrid retrieval.
    This uses the pre-loaded hybrid retriever from the RAG system.
    """
    hybrid_retriever = rag_system.domain_hybrid_retrievers[domain_key]
    
    try:
        # Get hybrid retrieval results (using pre-loaded indexes)
        retrieved_nodes = hybrid_retriever.retrieve(
            query, 
            top_k=ProcessingConfig.HYBRID_TOTAL_TOP_K  # You can adjust this or make it configurable
        )
        
        if not retrieved_nodes:
            logger.warning(f"⚠️ No results from hybrid retrieval for domain {domain_key}")
            return None
        
        logger.info(f"Retrieved {len(retrieved_nodes)} hybrid results for {domain_key}")
        
            # Apply reranking if available
        if rag_system.reranker:
                print(f"  → Applying cross-encoder reranking...")
                passages = [(query, node.node.get_content()) for node in retrieved_nodes]
                scores = rag_system.reranker.predict(passages)
                
                scored_nodes = list(zip(scores, retrieved_nodes))
                scored_nodes.sort(key=lambda x: x[0], reverse=True)
                top_nodes = [node.node for _, node in scored_nodes[:ProcessingConfig.RERANKED_TOP_K]]
                
                print(f"  → Reranked to top {len(top_nodes)} results")
        else:
                # Use top results without reranking
                top_nodes = [node.node for node in retrieved_nodes[:ProcessingConfig.RERANKED_TOP_K]]
                print(f"  → Using top {len(top_nodes)} results (no reranking)")

        
        
        
        
        final_nodes = top_nodes[:ProcessingConfig.FINAL_RESPONSE_TOP_K]

        # Create context from top nodes
        context = "\n\n".join([node.get_content() for node in final_nodes])

            # Generate response using LLM
        domain_name = rag_system.domain_config.domains[domain_key].name
        prompt = PromptTemplates.DOMAIN_QUERY_PROMPT.format(
                domain_name=domain_name,
                context= system + summary + last_messages_except_last + context,
                query=query
        )
        
#         # Generate response using pre-loaded LLM
#         domain_name = rag_system.domain_config.domains[domain_key].name
#         prompt = f"""Based on the following information from {domain_name}:

# {context}

# Question: {query}
 
# Please provide a detailed answer based only on the provided context. If the context doesn't contain enough information, state that clearly."""
        print("Query to OPENAI from algorit,.py line 226")
        response = rag_system.llm.complete(prompt)
        return str(response)
    except Exception as e:
        logger.error(f"Error in hybrid query for domain {domain_key}: {e}")
        return None

def synthesize_multi_domain_response(rag_system: Any, query: str, domain_responses: Dict) -> str:
    """
    Synthesize responses from multiple domains using the pre-loaded LLM.
    """
    if len(domain_responses) == 1:
        domain_data = list(domain_responses.values())[0]
        return f"**{domain_data['domain_name']} Information:**\n\n{domain_data['response']}"
    
    # Sort by priority for multi-domain responses
    sorted_responses = sorted(
        domain_responses.items(),
        key=lambda x: x[1]['priority']
    )
    
    domain_responses_text = ""
    for domain_key, data in sorted_responses:
        domain_responses_text += f"""
**{data['domain_name']}:**
{data['response']}

"""
    
        synthesis_prompt = PromptTemplates.SYNTHESIS_PROMPT.format(
            query=query,
            domain_responses=domain_responses_text
        )
    
    try:
        print("✅Final Response generation from algoritm.py line 261")
        final_response = rag_system.llm.complete(synthesis_prompt)
        return str(final_response)
    except Exception as e:
        logger.error(f"Error in synthesis: {e}")
        # Fallback: concatenate responses
        response_parts = []
        for _, data in sorted_responses:
            response_parts.append(f"**{data['domain_name']}:**\n{data['response']}")
        return "\n\n".join(response_parts)