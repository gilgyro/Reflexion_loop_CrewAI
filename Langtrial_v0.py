import os
from typing import TypedDict
import chromadb
from chromadb.utils import embedding_functions

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langgraph.graph import StateGraph, END

# ==========================================
# 1. STATE DEFINITION
# ==========================================
# In LangGraph, the state is passed between nodes. 
# Each node returns a dictionary of the keys it wants to update.
class GraphState(TypedDict):
    original_query: str
    current_query: str
    context_docs: str
    retrieval_score: float
    draft_answer: str
    feedback: str
    retrieval_loops: int
    reflexion_loops: int
    max_loops: int

# ==========================================
# 2. LOCAL LLM SETUP (100% OFFLINE)
# ==========================================
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
print(f"Loading {model_id} into RAM. This is 100% offline...")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float16
)

hf_pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=None,
    temperature=0.3,
    do_sample=True,
    return_full_text=False # Prevents prompt echoing
)

# Standard LangChain LLM wrapper
llm = HuggingFacePipeline(pipeline=hf_pipe)

# ==========================================
# 3. CHROMADB SETUP
# ==========================================
chroma_client = chromadb.Client()
ef = embedding_functions.DefaultEmbeddingFunction()

collection = chroma_client.get_or_create_collection(name="langgraph_rag", embedding_function=ef)
collection.add(
    documents=[
        "The company's Q3 revenue grew by 15% due to AI adoption.",
        "In Q4, revenue growth slowed to 5% due to supply chain issues.",
        "Reflexion loops allow LLMs to self-correct by generating feedback."
    ],
    ids=["doc1", "doc2", "doc3"]
)

# ==========================================
# 4. PROMPT TEMPLATES
# ==========================================
# We use standard LangChain prompts to instruct our local model
translate_prompt = PromptTemplate.from_template(
    "You are a search optimization AI.\n"
    "The search query '{current_query}' failed to find good results.\n"
    "Original user intent: '{original_query}'\n"
    "Rewrite this into a highly optimized search keyword string.\n"
    "Output ONLY the new search string, nothing else.\n"
    "Rewritten Query:"
)

generate_prompt = PromptTemplate.from_template(
    "You are an AI assistant. Answer the user's query strictly based on the context provided.\n"
    "If the answer is not in the context, say 'I do not know.'\n\n"
    "Query: {original_query}\n"
    "Context: {context_docs}\n"
    "Previous Feedback to improve on (if any): {feedback}\n\n"
    "Answer:"
)

reflect_prompt = PromptTemplate.from_template(
    "You are an AI grader evaluating a draft answer.\n"
    "Query: {original_query}\n"
    "Context: {context_docs}\n"
    "Draft Answer: {draft_answer}\n\n"
    "Critique the draft. Does it accurately answer the query using ONLY the provided context?\n"
    "If it is perfect, output exactly the word 'PASS'.\n"
    "If it is flawed, hallucinated, or misses details, provide 1 sentence of actionable feedback.\n"
    "Evaluation:"
)

# Chains combining Prompt -> LLM -> String Output
translate_chain = translate_prompt | llm | StrOutputParser()
generate_chain = generate_prompt | llm | StrOutputParser()
reflect_chain = reflect_prompt | llm | StrOutputParser()

# ==========================================
# 5. GRAPH NODES (AGENT ACTIONS)
# ==========================================

def retrieve_node(state: GraphState):
    """Retrieves documents and calculates similarity."""
    print(f"\n--- [NODE: RETRIEVE] Searching for: {state['current_query']} ---")
    
    results = collection.query(
        query_texts=[state['current_query']],
        n_results=2,
        include=["documents", "distances"]
    )
    
    if results['documents'][0]:
        context = "\n".join(results['documents'][0])
        # Convert L2 distance to a 0.0 - 1.0 score
        distance = results['distances'][0][0]
        score = 1.0 / (1.0 + distance)
    else:
        context = ""
        score = 0.0
        
    print(f"--- [DEBUG] Score: {score:.2f} ---")
    return {"context_docs": context, "retrieval_score": score}

def translate_node(state: GraphState):
    """Rewrites the query using the LLM."""
    print("\n--- [NODE: TRANSLATE] Score too low. Rewriting Query ---")
    new_query = translate_chain.invoke({
        "current_query": state['current_query'],
        "original_query": state['original_query']
    }).strip()
    
    return {
        "current_query": new_query, 
        "retrieval_loops": state['retrieval_loops'] + 1
    }

def generate_node(state: GraphState):
    """Generates the answer based on context and feedback."""
    print("\n--- [NODE: GENERATE] Drafting Answer ---")
    answer = generate_chain.invoke({
        "original_query": state['original_query'],
        "context_docs": state['context_docs'],
        "feedback": state['feedback']
    }).strip()
    
    return {"draft_answer": answer}

def reflect_node(state: GraphState):
    """Evaluates the generated answer."""
    print("\n--- [NODE: REFLECT] Evaluating Draft ---")
    evaluation = reflect_chain.invoke({
        "original_query": state['original_query'],
        "context_docs": state['context_docs'],
        "draft_answer": state['draft_answer']
    }).strip()
    
    return {
        "feedback": evaluation,
        "reflexion_loops": state['reflexion_loops'] + 1
    }

# ==========================================
# 6. CONDITIONAL GATES (ROUTING LOGIC)
# ==========================================

def retrieval_gate(state: GraphState):
    """Routes based on retrieval score."""
    THRESHOLD = 0.70
    if state['retrieval_score'] < THRESHOLD and state['retrieval_loops'] < state['max_loops']:
        return "translate"
    return "generate"

def reflexion_gate(state: GraphState):
    """Routes based on reflection feedback."""
    if "PASS" in state['feedback'].upper() or state['reflexion_loops'] >= state['max_loops']:
        print("\n--- [GATE] Answer Approved. Finishing. ---")
        return "end"
    print("\n--- [GATE] Critique Received. Routing back to Generate. ---")
    return "generate"

# ==========================================
# 7. COMPILE THE LANGGRAPH
# ==========================================
workflow = StateGraph(GraphState)

# Add Nodes
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("translate", translate_node)
workflow.add_node("generate", generate_node)
workflow.add_node("reflect", reflect_node)

# Set Entry Point
workflow.set_entry_point("retrieve")

# Add Conditional Edges
workflow.add_conditional_edges(
    "retrieve",
    retrieval_gate,
    {
        "translate": "translate",
        "generate": "generate"
    }
)

workflow.add_conditional_edges(
    "reflect",
    reflexion_gate,
    {
        "generate": "generate",
        "end": END
    }
)

# Add Standard Edges (Unconditional paths)
workflow.add_edge("translate", "retrieve") # Loop back after translating
workflow.add_edge("generate", "reflect")   # Always evaluate after generating

# Compile
app = workflow.compile()

# ==========================================
# 8. EXECUTION
# ==========================================
if __name__ == "__main__":
    user_query = "What was the financial expansion related to artificial intelligence?"
    
    # Initialize the starting state
    initial_state = {
        "original_query": user_query,
        "current_query": user_query,
        "context_docs": "",
        "retrieval_score": 0.0,
        "draft_answer": "",
        "feedback": "",
        "retrieval_loops": 0,
        "reflexion_loops": 0,
        "max_loops": 6
    }
    
    # Run the compiled graph
    final_state = app.invoke(initial_state)
    
    print("\n" + "="*50)
    print("FINAL OUTPUT:")
    print("="*50)
    print(f"Original Query: {final_state['original_query']}")
    print(f"Final Translated Query: {final_state['current_query']}")
    print(f"Retrieval Score: {final_state['retrieval_score']:.2f}")
    print(f"Retrieval Loops Used: {final_state['retrieval_loops']}")
    print(f"Reflexion Loops Used: {final_state['reflexion_loops']}")
    print(f"\nFinal Answer:\n{final_state['draft_answer']}")