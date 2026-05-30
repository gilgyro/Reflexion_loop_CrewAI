import os
# KILL SWITCHES: Physically prevent CrewAI and LiteLLM from falling back to OpenAI
os.environ["OPENAI_API_KEY"] = "NA" 
os.environ["LITELLM_LOCAL_MODEL_FALLBACK"] = "False"

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, PrivateAttr
import chromadb
from chromadb.utils import embedding_functions

# Import LangChain Base to satisfy CrewAI's strict type checker
from langchain.llms.base import LLM

# crewAI imports
from crewai import Agent, Task, Crew
from crewai.flow.flow import Flow, listen, start, router

# ==========================================
# 0. THE BULLETPROOF LOCAL LLM CLASS
# ==========================================
class PureLocalLLM(LLM):
    """
    A custom wrapper that forces CrewAI to run HuggingFace strictly in-memory.
    By bypassing standard wrappers, we completely eliminate the OpenAI fallback bug.
    """
    _tokenizer: Any = PrivateAttr()
    _model: Any = PrivateAttr()

    def __init__(self, model_id="Qwen/Qwen2.5-1.5B-Instruct", **kwargs):
        super().__init__(**kwargs)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        print(f"\n[SYSTEM] Loading {model_id} directly into RAM. This is 100% offline...")
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            torch_dtype=torch.float16 # Halves RAM usage
        )

    @property
    def _llm_type(self) -> str:
        return "custom_pure_local"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager: Optional[Any] = None, **kwargs: Any) -> str:
        # 1. Convert CrewAI's prompt into tensor tokens
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        
        # 2. Generate the response locally
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.3,
            do_sample=True,
            pad_token_id=self._tokenizer.eos_token_id
        )
        
        # 3. Strip the prompt out so the agent only sees the generated answer
        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_length:]
        return self._tokenizer.decode(generated_tokens, skip_special_tokens=True)

# Instantiate our custom offline LLM
local_llm = PureLocalLLM()

# ==========================================
# 1. HANDOUTS.MD / AGENTS.MD INJECTION
# ==========================================
def load_handouts(filepath: str = "handouts.md") -> str:
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            return f"\n\n=== GLOBAL PROJECT GUIDELINES (from {filepath}) ===\n{f.read()}"
    return ""

GLOBAL_GUIDELINES = load_handouts()

# ==========================================
# 2. STATE DEFINITION (WITH MEMORY)
# ==========================================
class RAGState(BaseModel):
    chat_history: List[Dict[str, str]] = []
    original_query: str
    current_query: str
    context_docs: str = ""
    retrieval_score: float = 0.0
    draft_answer: str = ""
    feedback: str = ""
    retrieval_loops: int = 0
    reflexion_loops: int = 0
    max_loops: int = 2
    is_satisfactory: bool = False

# ==========================================
# 3. CHROMADB SETUP
# ==========================================
chroma_client = chromadb.Client()
# Downloads a tiny offline embedding model (~80MB) on first run
ef = embedding_functions.DefaultEmbeddingFunction() 

collection = chroma_client.get_or_create_collection(name="rag_docs", embedding_function=ef)
collection.add(
    documents=[
        "The company's Q3 revenue grew by 15% due to AI adoption.",
        "In Q4, revenue growth slowed to 5% due to supply chain issues.",
        "Reflexion loops allow LLMs to self-correct by generating feedback."
    ],
    ids=["doc1", "doc2", "doc3"]
)

# ==========================================
# 4. CREWAI AGENTS & TASKS
# ==========================================
translator_agent = Agent(
    role="Query Translation Specialist",
    goal="Rewrite search queries to maximize vector database retrieval.",
    backstory=f"You are an expert at understanding user intent. {GLOBAL_GUIDELINES}",
    llm=local_llm, 
    allow_delegation=False, # CRITICAL to prevent agent confusion
    verbose=True
)

def get_translation_task(state: RAGState) -> Task:
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in state.chat_history[-3:]])
    return Task(
        description=f"Context:\n{history_str}\n\n"
                    f"Original user intent: '{state.original_query}'. "
                    f"Rewrite this query into a highly optimized search string. Output ONLY the new query.",
        expected_output="A single search string.",
        agent=translator_agent
    )

generator_agent = Agent(
    role="Knowledge Synthesizer",
    goal="Generate accurate answers based on context.",
    backstory=f"You are a precise assistant. {GLOBAL_GUIDELINES}",
    llm=local_llm,
    allow_delegation=False,
    verbose=True
)

def get_generation_task(state: RAGState) -> Task:
    feedback_prompt = f"\nCritique from previous attempt: {state.feedback}" if state.feedback else ""
    return Task(
        description=f"Answer '{state.original_query}' using ONLY this context: {state.context_docs}. {feedback_prompt}",
        expected_output="A clear, concise answer.",
        agent=generator_agent
    )

reflector_agent = Agent(
    role="Quality Assurance Reviewer",
    goal="Critique the generated answer for accuracy.",
    backstory=f"You are a harsh critic. {GLOBAL_GUIDELINES}",
    llm=local_llm,
    allow_delegation=False,
    verbose=True
)

def get_reflection_task(state: RAGState) -> Task:
    return Task(
        description=f"Evaluate this answer: '{state.draft_answer}'. "
                    f"Original query: '{state.original_query}'. "
                    f"Context: '{state.context_docs}'. "
                    f"If accurate, output 'PASS'. Otherwise, output feedback.",
        expected_output="'PASS' or constructive feedback.",
        agent=reflector_agent
    )

# ==========================================
# 5. CREWAI STATE-MACHINE FLOW
# ==========================================
class AutonomousRAGFlow(Flow[RAGState]):
    
    @start()
    def retrieve_documents(self):
        print(f"\n--- [STATE] Retrieving for query: {self.state.current_query} ---")
        
        results = collection.query(
            query_texts=[self.state.current_query],
            n_results=2,
            include=["documents", "distances"]
        )
        
        if results['documents'][0]:
            self.state.context_docs = "\n".join(results['documents'][0])
            distance = results['distances'][0][0] 
            self.state.retrieval_score = 1.0 / (1.0 + distance)
        else:
            self.state.context_docs = ""
            self.state.retrieval_score = 0.0

    @router(retrieve_documents)
    def retrieval_gate(self):
        THRESHOLD = 0.70 
        if self.state.retrieval_score < THRESHOLD and self.state.retrieval_loops < self.state.max_loops:
            return "translate_query"
        return "generate_answer"

    @listen("translate_query")
    def translate_query(self):
        print("\n--- [STATE] Translating Query ---")
        translation_crew = Crew(agents=[translator_agent], tasks=[get_translation_task(self.state)])
        self.state.current_query = translation_crew.kickoff().raw.strip()
        self.state.retrieval_loops += 1
        self.retrieve_documents()

    @listen("generate_answer")
    def generate_answer(self):
        print("\n--- [STATE] Generating Answer ---")
        generation_crew = Crew(agents=[generator_agent], tasks=[get_generation_task(self.state)])
        self.state.draft_answer = generation_crew.kickoff().raw
        self.evaluate_reflexion()

    def evaluate_reflexion(self):
        print("\n--- [STATE] Initiating Reflexion Loop ---")
        reflexion_crew = Crew(agents=[reflector_agent], tasks=[get_reflection_task(self.state)])
        evaluation = reflexion_crew.kickoff().raw.strip()
        
        if "PASS" in evaluation.upper() or self.state.reflexion_loops >= self.state.max_loops:
            self.state.is_satisfactory = True
        else:
            print("\n--- [STATE] Critique Received. Regenerating ---")
            self.state.feedback = evaluation
            self.state.reflexion_loops += 1
            self.generate_answer()

# ==========================================
# 6. EXECUTION
# ==========================================
if __name__ == "__main__":
    mock_history = [
        {"role": "User", "content": "How did the company perform in Q3?"},
        {"role": "Assistant", "content": "The company's Q3 revenue grew by 15% due to AI adoption."}
    ]
    
    follow_up_query = "And what about Q4?"
    
    rag_flow = AutonomousRAGFlow(
        initial_state=RAGState(
            chat_history=mock_history,
            original_query=follow_up_query,
            current_query=follow_up_query
        )
    )
    
    rag_flow.kickoff()
    
    print("\n" + "="*50)
    print("FINAL OUTPUT:")
    print("="*50)
    print(f"Original User Query: {rag_flow.state.original_query}")
    print(f"Translated Contextual Query: {rag_flow.state.current_query}")
    print(f"\nFinal Answer:\n{rag_flow.state.draft_answer}")