# Import for command-line argument parsing
import argparse
# Import for file path operations (cross-platform compatibility)
from pathlib import Path
# Import to load environment variables from .env file
from dotenv import load_dotenv


# Load environment variables from .env file (needed for API keys)
load_dotenv()


# Import Document class for creating document objects with metadata
from langchain_core.documents import Document
# Import text splitter that respects Python syntax when chunking code
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
# Import Chroma vector database for storing and searching embeddings
from langchain_chroma import Chroma
# Import HuggingFace embeddings model to convert text to vectors
from langchain_huggingface import HuggingFaceEmbeddings
# Import ChatOpenAI for the LLM that powers the agent
from langchain_openai import ChatOpenAI
# Import function to create a retriever tool for the agent
from langchain_core.tools.retriever import create_retriever_tool
# Import function to create an agent that uses tools
from langchain.agents import create_agent


# Set maximum characters per chunk (balance between context and granularity)
CHUNK_SIZE = 1500


# ============================================================================
# CHUNKING STRATEGY - KEY POINTS & Q&A
# ============================================================================
#
# Q1: How does chunking work with chunk_size=256?
# A1: Counts CHARACTERS (not functions). RecursiveCharacterTextSplitter splits 
#     at logical boundaries: newlines first, then brackets/delimiters, respecting 
#     Python syntax. A class with 10 functions results in 5-8+ chunks total.
#
# Q2: If a single function is 350 characters (>256), how does it split?
# A2: The function gets split ACROSS 2+ CHUNKS:
#     ├─ CHUNK 1 (0-256 chars): Function start + middle logic
#     ├─ CHUNK 2 (224-480 chars): Function end + return statement
#     └─ chunk_overlap=32: Last 32 chars of Chunk 1 = first 32 chars of Chunk 2
#
# Q3: When you ask agent "What does this function do?" with split function, 
#     what happens?
# A3: TWO SCENARIOS:
#     Scenario A (Good - both chunks retrieved):
#     ├─ User question: "What does dataprocess function do?"
#     ├─ as_retriever() finds both chunks are highly similar (0.92, 0.88)
#     ├─ Both are in top k=4 results → returned together
#     └─ Agent gets complete function → accurate answer
#
#     Scenario B (Bad - split function partially retrieved):
#     ├─ User question: "How does validation work?" (less specific)
#     ├─ validate_schema() chunk: 0.95 (higher relevance!)
#     ├─ dataprocess() chunk 1: 0.89
#     ├─ dataprocess() chunk 2: 0.85 ← DROPPED (k=4 limit)
#     ├─ Agent receives only Chunk 1 (incomplete)
#     └─ Missing: error handling, return statement
#
# Q4: Why is chunk_overlap=32 not perfect for split functions?
# A4: Overlap only shows 32 chars (~1-2 lines) of connection. If Chunk 2 isn't 
#     retrieved, agent sees incomplete logic and may misinterpret or miss 
#     critical functionality (error handling, return logic, etc).
#
# Q5: What are the limitations of chunking?
# A5: ├─ k=4 limit: Only top 4 most similar chunks returned
#     ├─ If class has 10 functions, might miss 2-3 functions not in top 4
#     ├─ If function spans 2 chunks, might get only 1 chunk if query is vague
#     └─ chunk_overlap=32 is tiny - just 1-2 lines, not enough for large functions
#
# Q6: What are solutions to improve retrieval?
# A6: ├─ Increase k: search_kwargs={"k": 8} - more chunks retrieved
#     ├─ Use fetch_k: search_kwargs={"k": 4, "fetch_k": 20} - fetch 20, return top 4
#     ├─ Increase chunk_size: chunk_size=512 - keeps more code together
#     └─ Trade-off: Higher k/chunk_size = complete results but slower retrieval
#
# Q7: What's the ideal chunk_size for typical Python classes?
# A7: ├─ chunk_size=256: Good for granular search, but functions often split
#     ├─ chunk_size=512: Better for keeping functions whole, fewer splits
#     └─ chunk_size=1024+: Entire classes in chunks, might miss specific details
#
# ============================================================================


# ============================================================================
# FUNCTION: load_codebase
# ============================================================================
# PURPOSE: Recursively load all Python files from a repository into Document objects
# 
# WORKFLOW:
#   1. Scans the entire directory tree for .py files
#   2. Reads each file's content as plain text
#   3. Wraps content in Document objects with metadata (source file path)
#   4. Returns a list ready for chunking and embedding
#
# INPUT:  repo_path (str) - path to the root directory containing Python files
# OUTPUT: list of Document objects, each containing file content + metadata
# ============================================================================
def load_codebase(repo_path: str) -> list:
   docs = []
   for path in Path(repo_path).rglob("*.py"):
       text = path.read_text(encoding="utf-8", errors="ignore")
       docs.append(Document(page_content=text, metadata={"source": str(path)}))
   return docs




# ============================================================================
# FUNCTION: chunk_code
# ============================================================================
# PURPOSE: Split large Python documents into smaller, overlapping chunks
#
# WHY CHUNKING IS NEEDED:
#   - LLMs have context limits (can't process entire large files)
#   - Vector stores work better with smaller, focused chunks
#   - Overlap preserves context at chunk boundaries (no broken logic)
#
# CHUNKING STRATEGY:
#   - RecursiveCharacterTextSplitter uses Python-aware splitting
#   - Respects syntax: splits at newlines/brackets first, not mid-token
#   - chunk_size=256: Maximum 256 characters per chunk (balance: context vs speed)
#   - chunk_overlap=32: Last 32 chars of chunk N = first 32 chars of chunk N+1
#
# EXAMPLE:
#   Original: "def func_a():\n    return 42\n\ndef func_b():\n    return 100"
#   Chunk 1: "def func_a():\n    return 42" (up to 256 chars)
#   Chunk 2: "return 42\n\ndef func_b():\n    return 100" (overlaps by 32 chars)
#
# INPUT:  docs (list) - Document objects with full file content
# OUTPUT: list of chunked Document objects (more chunks than input docs)
# ============================================================================
def chunk_code(docs: list) -> list:
   splitter = RecursiveCharacterTextSplitter.from_language(
       language=Language.PYTHON,
       chunk_size=CHUNK_SIZE,
       chunk_overlap=32,
   )
   return splitter.split_documents(docs)




# ============================================================================
# FUNCTION: build_vector_store
# ============================================================================
# PURPOSE: Convert code chunks into embeddings and store them in a vector database
#
# EMBEDDINGS EXPLAINED:
#   - Each chunk is converted to a numerical vector (e.g., 384 dimensions)
#   - Similar code chunks have similar vectors in vector space
#   - "all-MiniLM-L6-v2" model: lightweight, fast, good for code understanding
#
# VECTOR DATABASE (CHROMA):
#   - Stores embeddings alongside original chunk content
#   - Enables fast semantic similarity search
#   - Later retrieval: user query → embedding → find similar vectors → return chunks
#
# WORKFLOW:
#   1. Initialize embedding model: "all-MiniLM-L6-v2" (sentence transformers)
#   2. For each chunk: text → embedding vector
#   3. Store in Chroma: embedding vector + original text + metadata
#   4. Build index for fast similarity search
#
# INPUT:  chunks (list) - Chunked Document objects
# OUTPUT: Chroma vector store ready for semantic search
# ============================================================================
def build_vector_store(chunks: list) -> Chroma:
   embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
   return Chroma.from_documents(chunks, embedding=embeddings)




# ============================================================================
# FUNCTION: build_agent
# ============================================================================
# PURPOSE: Create an AI agent that can search code using semantic similarity
#
# WHAT IS as_retriever()?
# ─────────────────────────────────────────────────────────────────────────
#   Converts a vector store (database) into a RETRIEVER TOOL (search engine)
#   The retriever is the core of the RAG (Retrieval-Augmented Generation) system
#
# HOW USER QUERY BECOMES EMBEDDINGS AND FETCHES CHUNKS:
# ─────────────────────────────────────────────────────────────────────────
#   STEP 1: User asks question
#   ├─ Example: "What functions are in utils.py?"
#   │
#   STEP 2: Agent decides to call search_codebase tool
#   ├─ LLM (ChatOpenAI) reads system_prompt: "Always use search_codebase..."
#   │
#   STEP 3: as_retriever() is invoked with the user question
#   ├─ Internally: as_retriever() takes the question string
#   │
#   STEP 4: Question converted to embedding vector
#   ├─ Uses SAME embedding model (all-MiniLM-L6-v2) as chunks
#   ├─ "What functions are in utils.py?" → [0.234, -0.156, 0.892, ...] (384 dims)
#   │
#   STEP 5: Vector similarity search in Chroma database
#   ├─ Computes cosine similarity: question_vector vs all_chunk_vectors
#   ├─ Finds chunks with highest similarity scores
#   │
#   STEP 6: Return top k=4 most similar chunks
#   ├─ search_kwargs={"k": 4} specifies: return 4 best matches
#   ├─ Each chunk includes: page_content (code) + metadata (source file)
#   │
#   STEP 7: LLM receives retrieved chunks
#   ├─ Reads the actual code from matching chunks
#   ├─ References source files from metadata
#   │
#   STEP 8: Generate answer based on retrieved context
#   └─ "Based on the code I found in utils.py: function_a(), function_b()..."
#
# SEMANTIC SIMILARITY vs KEYWORD MATCH:
# ─────────────────────────────────────────────────────────────────────────
#   Keyword Match (bad):
#   ├─ Search for "function" only matches lines with word "function"
#   ├─ Misses: "def my_utility():" (no word "function")
#   │
#   Semantic Match (good):
#   ├─ Embedding understands meaning: "functions", "def", "methods" are related
#   ├─ Finds: "def my_utility():" because it semantically matches the question
#
# PARAMETERS EXPLAINED:
# ─────────────────────────────────────────────────────────────────────────
#   as_retriever(search_kwargs={"k": 4}):
#   ├─ k=4: Return top 4 most relevant chunks
#   ├─ Higher k = more context but slower retrieval
#   ├─ Lower k = faster but less context
#   │
#   name="search_codebase":
#   ├─ Tool identifier used by agent logs and debugging
#   ├─ Agent references it: "Using tool: search_codebase"
#   │
#   description="Search the codebase...":
#   ├─ Tells LLM when to use this tool
#   ├─ Used by LLM's decision-making: "This tool is for searching code"
#
# INPUT:  vector_store (Chroma) - Database with embedded chunks
# OUTPUT: Agent object with retriever tool and LLM integrated
# ============================================================================
def build_agent(vector_store: Chroma):
   retriever_tool = create_retriever_tool(
       vector_store.as_retriever(search_kwargs={"k": 4}),
       name="search_codebase",
       description="Search the codebase for relevant functions, classes, or logic.",
   )
   llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
   return create_agent(
       llm, 
       tools=[retriever_tool],
       system_prompt=(
           "You are a senior engineer. Always use search_codebase before answering. "
           "Reference specific file and function names. "
           "If not found say 'I could not find that in the codebase'."
       ),
   )




# ============================================================================
# MAIN EXECUTION BLOCK
# ============================================================================
# PURPOSE: Initialize RAG system and start interactive agent loop
#
# INITIALIZATION WORKFLOW:
#   1. load_codebase() → Load all .py files as Document objects
#   2. chunk_code() → Split large files into manageable 256-char chunks
#   3. build_vector_store() → Convert chunks to embeddings & store in Chroma DB
#   4. build_agent() → Create LLM agent with retriever tool
#
# INTERACTIVE LOOP:
#   - User enters question in terminal
#   - Agent streams response in real-time
#   - User can ask follow-up questions or type 'exit' to quit
# ============================================================================
# Script entry point - only runs when file is executed directly (not imported)
if __name__ == "__main__":

   # Create argument parser for command-line options
   parser = argparse.ArgumentParser()
   # Add optional argument for repository path (defaults to sample_project)
   parser.add_argument("--repo", default=str(Path(__file__).parent.parent / "sample_project"))
   # Parse the command-line arguments
   args = parser.parse_args()
   # Convert repo path to absolute path for reliability
   repo_path = str(Path(args.repo).resolve())



   # Load all Python files from the specified repository
   docs = load_codebase(repo_path)
   # Split documents into chunks for embedding
   chunks = chunk_code(docs)
   # Print summary of loaded files and generated chunks
   print(f"Loaded {len(docs)} files → {len(chunks)} chunks (chunk_size={CHUNK_SIZE})")



   # Create vector database from chunked code
   vector_store = build_vector_store(chunks)
   # Create the AI agent with search capabilities
   agent = build_agent(vector_store)



   # Inform user that agent is ready for queries
   print("Ready. Ask your question. Type 'exit' to quit")
   # Main loop for interactive query handling
   while True:
       # Get user input and strip whitespace
       question = input("\nYou: ").strip()
       # Exit loop if user provides empty input or exit/quit command
       if not question or question.lower() in ("exit", "quit"):
           break

       # Stream agent responses for real-time output (avoid waiting for full completion)
       for step in agent.stream(
           # Pass user question as a message to the agent
           {"messages": [{"role": "user", "content": question}]},
           # Return values (messages) rather than individual tool calls
           stream_mode="values",
       ):
           # Get the last message from the current step
           last_msg = step["messages"][-1]
           # Check if this message is a tool call (not a final response)
           if not getattr(last_msg, "tool_calls", None):
               # Print agent's final response to user
               print(f"Agent: {last_msg.content}")
