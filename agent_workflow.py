import os

# KILL SWITCH: Prevents CrewAI from attempting silent OpenAI fallbacks
os.environ["OPENAI_API_KEY"] = "NA"

from typing import List, Dict, Any
from pydantic import BaseModel
import chromadb
from chromadb.utils import embedding_functions

# crewAI imports
from crewai import Agent, Task, Crew, LLM
from crewai.flow.flow import Flow, listen, start, router

# ==========================================
# 1. CONFIGURATION & STATE DEFINITION
# ==========================================

# Configure Ollama LLM for crewAI
# Ensure Ollama is running locally (e.g., `ollama run llama3`)
ollama_llm = LLM(
    model="ollama/llama3", 
    base_url="ollama_link"
)

class RAGState(BaseModel):
    """Holds the state across the entire Flow."""
    original_query: str
    current_query: str
    context_docs: str = ""
    retrieval_score: float = 0.0
    draft_answer: str = ""
    feedback: str = ""
    retrieval_loops: int = 0
    reflexion_loops: int = 0
    max_loops: int = 5
    is_satisfactory: bool = False

# ==========================================
# 2. CHROMADB SETUP
# ==========================================

# Initialize ChromaDB client and embedding function
chroma_client = chromadb.Client()
# We use the default all-MiniLM-L6-v2, but you can swap this for an Ollama embedding function
ef = embedding_functions.DefaultEmbeddingFunction() 

# For demonstration, we create a collection and add dummy data.
# In a real system, you would connect to a persistent client.
collection = chroma_client.get_or_create_collection(name="rag_docs", embedding_function=ef)
collection.add(
    documents=[
        "The company's Q3 revenue grew by 15% due to AI adoption.",
        "Reflexion loops allow LLMs to self-correct by generating feedback.",
        "ChromaDB stores embeddings and supports L2, Cosine, and IP distances."
    ],
    ids=["doc1", "doc2", "doc3"]
)

# ==========================================
# 3. CREWAI AGENTS & TASKS
# ==========================================

# -- Agent: Translator (Query Rewriter) --
translator_agent = Agent(
    role="Query Translation Specialist",
    goal="Rewrite search queries to maximize vector database retrieval similarity.",
    backstory="You are an expert at understanding user intent and translating vague queries into highly specific keywords tailored for vector search.",
    llm=ollama_llm,
    verbose=True
)

def get_translation_task(state: RAGState) -> Task:
    return Task(
        description=f"The query '{state.current_query}' failed to retrieve relevant documents. "
                    f"Original user intent: '{state.original_query}'. "
                    f"Rewrite this query into a highly optimized search string. Output ONLY the new query.",
        expected_output="A single string containing the optimized search query.",
        agent=translator_agent
    )

# -- Agent: Generator --
generator_agent = Agent(
    role="Knowledge Synthesizer",
    goal="Generate accurate answers strictly based on the provided context.",
    backstory="You are a precise assistant. If the context does not contain the answer, you state that you do not know.",
    llm=ollama_llm,
    verbose=True
)

def get_generation_task(state: RAGState) -> Task:
    feedback_prompt = f"\nCritique from previous attempt to fix: {state.feedback}" if state.feedback else ""
    return Task(
        description=f"Answer the query '{state.original_query}' using ONLY this context: {state.context_docs}. {feedback_prompt}",
        expected_output="A clear, concise answer based on the context.",
        agent=generator_agent
    )

# -- Agent: Reflector (Evaluator) --
reflector_agent = Agent(
    role="Quality Assurance Reviewer",
    goal="Critique the generated answer for accuracy, hallucinations, and completeness.",
    backstory="You are a harsh critic. You compare the generated answer against the retrieved context to ensure no external information was hallucinated.",
    llm=ollama_llm,
    verbose=True
)

def get_reflection_task(state: RAGState) -> Task:
    return Task(
        description=f"Evaluate this answer: '{state.draft_answer}'. "
                    f"Original query: '{state.original_query}'. "
                    f"Provided Context: '{state.context_docs}'. "
                    f"If the answer is accurate and grounded, output 'PASS'. "
                    f"If it hallucinates or misses the point, output actionable feedback on how to fix it.",
        expected_output="Either the word 'PASS' or a paragraph of constructive feedback.",
        agent=reflector_agent
    )

# ==========================================
# 4. CREWAI STATE-MACHINE FLOW
# ==========================================

class AutonomousRAGFlow(Flow[RAGState]):
    
    @start()
    def retrieve_documents(self):
        """Fetches documents and calculates similarity score."""
        print(f"\n--- [STATE] Retrieving for query: {self.state.current_query} ---")
        
        results = collection.query(
            query_texts=[self.state.current_query],
            n_results=2,
            include=["documents", "distances"]
        )
        
        if results['documents'][0]:
            self.state.context_docs = "\n".join(results['documents'][0])
            # ChromaDB defaults to L2 distance. Lower distance = higher similarity.
            # Convert L2 distance to a 0-1 similarity score
            distance = results['distances'][0][0] 
            self.state.retrieval_score = 1.0 / (1.0 + distance)
        else:
            self.state.context_docs = ""
            self.state.retrieval_score = 0.0

        print(f"--- [DEBUG] Retrieval Score: {self.state.retrieval_score:.2f} ---")

    @router(retrieve_documents)
    def retrieval_gate(self):
        """Conditional Gate: Checks if score meets threshold."""
        THRESHOLD = 0.65
        
        if self.state.retrieval_score < THRESHOLD and self.state.retrieval_loops < self.state.max_loops:
            return "translate_query"
        return "generate_answer"

    @listen("translate_query")
    def translate_query(self):
        """Executes the translation agent and loops back to retrieval."""
        print("\n--- [STATE] Score too low. Translating Query ---")
        
        translation_crew = Crew(
            agents=[translator_agent],
            tasks=[get_translation_task(self.state)]
        )
        new_query = translation_crew.kickoff().raw.strip()
        
        self.state.current_query = new_query
        self.state.retrieval_loops += 1
        
        # Loop back to retrieval
        self.retrieve_documents()

    @listen("generate_answer")
    def generate_answer(self):
        """Generates the initial draft answer based on context."""
        print("\n--- [STATE] Context secured. Generating Answer ---")
        
        generation_crew = Crew(
            agents=[generator_agent],
            tasks=[get_generation_task(self.state)]
        )
        self.state.draft_answer = generation_crew.kickoff().raw
        
        self.evaluate_reflexion()

    def evaluate_reflexion(self):
        """Runs the Reflector agent to critique the generation."""
        print("\n--- [STATE] Initiating Reflexion Loop ---")
        
        reflexion_crew = Crew(
            agents=[reflector_agent],
            tasks=[get_reflection_task(self.state)]
        )
        evaluation = reflexion_crew.kickoff().raw.strip()
        
        if "PASS" in evaluation.upper() or self.state.reflexion_loops >= self.state.max_loops:
            self.state.is_satisfactory = True
            print("\n--- [STATE] Final Answer Approved ---")
        else:
            print("\n--- [STATE] Critique Received. Regenerating ---")
            self.state.feedback = evaluation
            self.state.reflexion_loops += 1
            # Loop back to generation with feedback
            self.generate_answer()

# ==========================================
# 5. EXECUTION
# ==========================================

if __name__ == "__main__":
    user_query = "What is the company's financial growth due to artificial intelligence?"
    
    # Initialize the Flow with the starting state
    rag_flow = AutonomousRAGFlow(
        initial_state=RAGState(
            original_query=user_query,
            current_query=user_query
        )
    )
    
    rag_flow.kickoff()
    
    print("\n" + "="*50)
    print("FINAL OUTPUT:")
    print("="*50)
    print(f"Original Query: {rag_flow.state.original_query}")
    print(f"Final Translated Query: {rag_flow.state.current_query}")
    print(f"Retrieval Score: {rag_flow.state.retrieval_score:.2f}")
    print(f"Loops Executed (Translation): {rag_flow.state.retrieval_loops}")
    print(f"Loops Executed (Reflexion): {rag_flow.state.reflexion_loops}")
    print(f"\nFinal Answer:\n{rag_flow.state.draft_answer}")