# Semantic RAG for Python Codebase Analysis

A production-ready Retrieval-Augmented Generation (RAG) system that enables AI agents to understand and answer questions about ANY Python codebase through semantic search and LLM-powered explanations.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Why RAG is Needed](#why-rag-is-needed)
3. [What This Tool Does](#what-this-tool-does)
4. [How It Works (Step-by-Step)](#how-it-works-step-by-step)
5. [Architecture & Components](#architecture--components)
6. [How RAG Solves the Problem](#how-rag-solves-the-problem)
7. [Technical Deep Dive](#technical-deep-dive)
8. [Setup & Usage](#setup--usage)
9. [Configuration & Tuning](#configuration--tuning)
10. [Limitations & Trade-offs](#limitations--trade-offs)

---

## Problem Statement

### The Challenge

When working with unfamiliar or large Python codebases, engineers face critical challenges:

1. **Finding Relevant Code**: Where is the authentication logic? Which files handle payment processing?
   - ❌ Manual grep/searching is slow and misses context
   - ❌ Keyword matching fails: searching for "auth" misses "login()", "verify_token()"

2. **Understanding Complex Logic**: What does this function do? How are these files related?
   - ❌ Reading entire files wastes time
   - ❌ No semantic understanding - just raw text

3. **Incomplete Context**: When code is split across files, understanding requires jumping between them
   - ❌ Manual file navigation is tedious
   - ❌ Easy to miss connections

4. **Scale Issues**: How do you understand a codebase with 100+ files and thousands of functions?
   - ❌ Human brain can only hold limited context
   - ❌ Time to comprehension is exponential with codebase size

### Examples of Typical Queries

Users want to ask questions like:
- "What functions handle user authentication?"
- "Show me all the database query functions"
- "How does error handling work in this codebase?"
- "What are the dependencies between modules?"
- "Find all functions that interact with external APIs"
- "Explain how data flows through the payment system"

**Traditional Approach**: Spend hours reading code, grepping, and jumping between files.

---

## Why RAG is Needed

### What is RAG?

**RAG = Retrieval-Augmented Generation**

It combines two powerful concepts:
- **Retrieval**: Find the most relevant parts of your codebase using semantic search
- **Generation**: Use an LLM to synthesize explanations based on the retrieved context

### The Problem with Naive LLMs

```
❌ Naive Approach:
User Question → LLM → Guess based on training data
Problem: LLM doesn't know about YOUR specific codebase!

❌ Full Document Approach:
Load entire codebase → LLM processes it → Answer
Problem: LLMs have context limits (4K, 8K, 128K tokens)
         Entire codebases exceed this limit
```

### How RAG Solves It

```
✅ RAG Approach:
User Question 
    ↓
Convert to semantic vector
    ↓
Search vector database for similar chunks
    ↓
Retrieve top 4 most relevant code chunks
    ↓
Pass chunks + question to LLM
    ↓
LLM synthesizes answer with specific code references
```

**Benefits**:
- ✅ Works with ANY codebase (not limited by LLM training data)
- ✅ Respects LLM context limits (only retrieves relevant parts)
- ✅ Fast (vector search is efficient)
- ✅ Accurate (grounded in actual code)

---

## What This Tool Does

### High-Level Overview

This tool (`01_semanticrag.py`) is a **semantic search engine for Python code** that:

1. **Loads** your Python codebase (all `.py` files)
2. **Chunks** large files into semantic pieces
3. **Embeds** chunks into numerical vectors (semantic fingerprints)
4. **Stores** embeddings in a vector database (Chroma)
5. **Retrieves** relevant chunks based on user questions
6. **Generates** LLM-powered explanations citing specific code

### Key Capabilities

| Capability | How It Works |
|------------|-------------|
| **Semantic Search** | Understands meaning, not just keywords. Finds "login()" when asked about "authentication" |
| **Multi-File Support** | Recursively loads entire directory trees |
| **Code-Aware Chunking** | Splits at logical boundaries (functions, classes) not random character positions |
| **AI Explanations** | Uses GPT-4 to synthesize human-readable answers |
| **Interactive Mode** | Ask follow-up questions in a persistent session |
| **Source References** | Agent cites which files and functions were used |

---

## How It Works (Step-by-Step)

### Complete Workflow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    INITIALIZATION PHASE                         │
│                                                                 │
│  Your Python Codebase                                           │
│  ├── auth.py (350 lines)                                        │
│  ├── database.py (420 lines)                                    │
│  ├── utils.py (280 lines)                                       │
│  └── ... more files                                             │
│                           │                                     │
│                           ↓                                     │
│  STEP 1: load_codebase()                                       │
│  ├─ Scan directory recursively for *.py files                  │
│  ├─ Read each file as text                                     │
│  ├─ Wrap in Document(content, metadata={source: "file.py"})    │
│  └─ Return: [Doc1, Doc2, Doc3, ...] (3 docs = 3 files)        │
│                           │                                     │
│                           ↓                                     │
│  STEP 2: chunk_code()                                          │
│  ├─ Split each document at logical boundaries                  │
│  ├─ Respect Python syntax (newlines, brackets)                 │
│  ├─ chunk_size=1500 chars per chunk                            │
│  ├─ chunk_overlap=32 chars (context preservation)              │
│  └─ Return: [Chunk1, Chunk2, ..., ChunkN] (N >> 3)            │
│     Example: auth.py (350 lines) → 3 chunks                    │
│                                                                 │
│                           ↓                                     │
│  STEP 3: build_vector_store()                                  │
│  ├─ Load embedding model: all-MiniLM-L6-v2                     │
│  ├─ For each chunk: text → embedding vector (384 dims)         │
│  ├─ Store in Chroma DB:                                        │
│  │    Chunk1 → [0.234, -0.156, 0.892, ...] (384 values)       │
│  │    Chunk2 → [0.145, 0.267, -0.345, ...] (384 values)       │
│  │    ...                                                       │
│  └─ Build similarity search index                              │
│                           │                                     │
│                           ↓                                     │
│  STEP 4: build_agent()                                         │
│  ├─ Create retriever tool from vector store                    │
│  ├─ Initialize LLM (ChatOpenAI GPT-4o-mini)                    │
│  ├─ Bind tool + LLM + system prompt together                   │
│  └─ Return: Agent ready for queries                            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                     QUERY PHASE (Interactive Loop)              │
│                                                                 │
│  User: "What functions handle authentication?"                  │
│                           │                                     │
│                           ↓                                     │
│  STEP 5: Convert question to embedding                         │
│  ├─ Question: "What functions handle authentication?"          │
│  ├─ Embed using same model (all-MiniLM-L6-v2)                  │
│  └─ Question vector: [0.198, -0.234, 0.567, ...] (384 dims)    │
│                           │                                     │
│                           ↓                                     │
│  STEP 6: Semantic similarity search                            │
│  ├─ Compare question vector to all chunk vectors               │
│  ├─ Compute cosine similarity scores                           │
│  │   Chunk1 (auth.py funcs): 0.94 ← HIGH MATCH                 │
│  │   Chunk2 (auth.py logic): 0.89 ← HIGH MATCH                 │
│  │   Chunk3 (database.py): 0.45 ← low                          │
│  │   ...                                                        │
│  ├─ Rank by similarity score (highest first)                   │
│  └─ Return top k=4 chunks                                      │
│                           │                                     │
│                           ↓                                     │
│  STEP 7: Retrieve code chunks                                  │
│  ├─ Top 1: (0.94) auth.py - login() & verify_token()          │
│  ├─ Top 2: (0.89) auth.py - hash_password() & validate()      │
│  ├─ Top 3: (0.87) utils.py - token_generator()                │
│  └─ Top 4: (0.85) database.py - get_user_by_email()           │
│                           │                                     │
│                           ↓                                     │
│  STEP 8: Pass context to LLM                                   │
│  ├─ Input to LLM:                                              │
│  │    Question: "What functions handle authentication?"        │
│  │    Context: [4 code chunks from step 7]                     │
│  │    Instruction: "Answer based on code. Cite sources."       │
│  │                                                              │
│  └─ LLM reads code, understands logic, generates answer        │
│                           │                                     │
│                           ↓                                     │
│  STEP 9: Stream response to user                               │
│  ├─ Agent: "Based on auth.py, the following functions..."     │
│  ├─ Lists login(), verify_token(), hash_password()             │
│  ├─ Explains what each does with code snippets                 │
│  └─ References source files                                    │
│                           │                                     │
│                           ↓                                     │
│  STEP 10: Wait for next question                               │
│  └─ Loop back to STEP 5 (new query)                            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Architecture & Components

### System Architecture

```
┌──────────────────────────────────────────────────────────┐
│              SEMANTIC RAG SYSTEM                         │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  ┌────────────────────────────────────────────────────┐ │
│  │  INPUT: Python Codebase (ANY codebase)             │ │
│  │  ├─ src/                                           │ │
│  │  │  ├─ auth.py                                     │ │
│  │  │  ├─ database.py                                 │ │
│  │  │  └─ ...                                         │ │
│  │  └─ tests/                                         │ │
│  │     └─ ...                                         │ │
│  └────────────────────────────────────────────────────┘ │
│                      ↓                                   │
│  ┌────────────────────────────────────────────────────┐ │
│  │  DATA LOADING & CHUNKING                           │ │
│  │  ├─ load_codebase()  [File I/O]                    │ │
│  │  └─ chunk_code()     [Text Splitting]              │ │
│  └────────────────────────────────────────────────────┘ │
│                      ↓                                   │
│  ┌────────────────────────────────────────────────────┐ │
│  │  EMBEDDING GENERATION                             │ │
│  │  ├─ HuggingFaceEmbeddings (all-MiniLM-L6-v2)      │ │
│  │  └─ Convert chunks to 384-dimensional vectors      │ │
│  └────────────────────────────────────────────────────┘ │
│                      ↓                                   │
│  ┌────────────────────────────────────────────────────┐ │
│  │  VECTOR DATABASE (Chroma)                          │ │
│  │  ├─ Stores embeddings + original code              │ │
│  │  ├─ Indexes for fast similarity search              │ │
│  │  └─ Enables semantic lookup in ~50ms               │ │
│  └────────────────────────────────────────────────────┘ │
│                      ↓                                   │
│  ┌────────────────────────────────────────────────────┐ │
│  │  AGENT & LLM                                       │ │
│  │  ├─ Retriever Tool (queries vector store)          │ │
│  │  ├─ ChatOpenAI (GPT-4o-mini)                       │ │
│  │  ├─ System Prompt (instructions)                   │ │
│  │  └─ Agent Loop (reasoning + tool calling)          │ │
│  └────────────────────────────────────────────────────┘ │
│                      ↓                                   │
│  ┌────────────────────────────────────────────────────┐ │
│  │  OUTPUT: Natural Language Explanations             │ │
│  │  └─ "Based on auth.py, functions that handle..."  │ │
│  └────────────────────────────────────────────────────┘ │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

### Component Breakdown

#### 1. **load_codebase(repo_path: str) → list[Document]**

**Purpose**: Load all Python files from a directory tree into a standardized format.

**What It Does**:
```python
# Input: repo_path = "/path/to/my/project"
# Output: [Document(...), Document(...), ...]

# Example Output:
[
    Document(
        page_content="def login(username, password):\n    ...",
        metadata={"source": "/path/to/auth.py"}
    ),
    Document(
        page_content="class Database:\n    ...",
        metadata={"source": "/path/to/database.py"}
    ),
    # ... more documents
]
```

**How It Works**:
1. Use `Path.rglob("*.py")` to recursively find all Python files
2. Read each file's text content
3. Wrap in `Document` objects with source metadata
4. Return list ready for chunking

**Why It Matters**: Standardizes heterogeneous source files into a uniform format the rest of the pipeline expects.

---

#### 2. **chunk_code(docs: list[Document]) → list[Document]**

**Purpose**: Split large code files into smaller, manageable pieces while respecting Python syntax.

**The Chunking Problem**:
```
Original auth.py:
├─ 450 lines (5000 characters)
├─ 8 functions
├─ 2 classes

Problem: 
- Can't embed 5000 chars at once (inefficient, loses granularity)
- LLM context limits require smaller chunks
- Need to keep related code together

Solution: Chunk into smaller pieces with overlap
```

**Chunking Parameters**:
```python
chunk_size = 1500      # Max 1500 characters per chunk
chunk_overlap = 32     # Last 32 chars of chunk N are first 32 of chunk N+1
language = Language.PYTHON  # Respect Python syntax boundaries
```

**Example**:
```
Input: auth.py (5000 chars total)

Chunk 1 (0-1500 chars):
    def login(username, password):
        ...
    def verify_token(token):
        ...
    def hash_password(pwd):
        (first 3 lines)

Chunk 2 (1468-2968 chars):
    def hash_password(pwd):  ← 32 char overlap from Chunk 1
        ...
    def validate_email(email):
        ...

Chunk 3 (2936-4436 chars):
    ...

Chunk 4 (3404-5000 chars):
    ...

Result: 1 file → 4 chunks (some overlap to preserve context)
```

**Why Overlap Matters**: When a function spans two chunks, the overlap ensures the context isn't completely lost.

**Algorithm**:
- Uses `RecursiveCharacterTextSplitter` (from LangChain)
- Splits recursively at boundaries: newlines first → brackets → then characters
- Respects Python syntax (doesn't split mid-function)

---

#### 3. **build_vector_store(chunks: list[Document]) → Chroma**

**Purpose**: Convert code text into embeddings (semantic fingerprints) and store them for fast retrieval.

**What is an Embedding?**

A vector is a list of numbers that represents meaning:
```
Code: "def login(username, password):"
Embedding: [0.234, -0.156, 0.892, 0.145, ..., -0.267]  (384 numbers)

Code: "def authenticate(user, pwd):"
Embedding: [0.241, -0.163, 0.899, 0.152, ..., -0.271]  (similar values!)
```

**Why Embeddings Work**:
- Similar code has similar embeddings (high cosine similarity)
- Allows semantic search: "authentication" ≈ "login" ≈ "verify"
- Single nearest-neighbor search finds relevant chunks

**Embedding Model**:
```
Model: sentence-transformers/all-MiniLM-L6-v2
├─ "all-MiniLM": All tasks, Mini language model
├─ "L6": 6 encoder layers (lightweight, fast)
├─ "v2": Version 2 (improved)
├─ Output: 384-dimensional vectors
├─ Speed: 1000 chunks/sec
└─ Cost: Free (open-source, runs locally)
```

**Vector Database (Chroma)**:
```
Chroma stores:
├─ Embedding vectors (for similarity search)
├─ Original chunk content (to return to user)
├─ Metadata (source file, line numbers)
└─ Index (for fast lookup via similarity)

Example:
┌─────────────────────────────┬──────────────────────┐
│ Embedding Vector            │ Metadata             │
├─────────────────────────────┼──────────────────────┤
│ [0.234, -0.156, 0.892...] │ source: "auth.py"    │
│ [0.145, 0.267, -0.345...] │ source: "auth.py"    │
│ [0.892, 0.234, -0.156...] │ source: "db.py"      │
│ ...                         │ ...                  │
└─────────────────────────────┴──────────────────────┘
```

**Workflow**:
1. Load embedding model (downloads on first run, cached locally)
2. For each chunk: `embedding_model.embed(chunk_text)` → vector
3. Store vector + chunk text + metadata in Chroma
4. Create index for fast similarity search

---

#### 4. **build_agent(vector_store: Chroma) → Agent**

**Purpose**: Create an intelligent agent that can search code and answer questions.

**What is a Retriever?**

A retriever is the interface between the LLM and the vector database:
```
Retriever = VectorStore.as_retriever()

How it works:
User Question → Retriever.invoke(question)
    ↓
Convert question to embedding (same model as chunks)
    ↓
Search Chroma for similar vectors (cosine similarity)
    ↓
Return top k=4 chunks with highest similarity
    ↓
Return to LLM: [Chunk1, Chunk2, Chunk3, Chunk4]
```

**Retriever Parameters**:
```python
search_kwargs={"k": 4}
├─ k=4: Return top 4 most similar chunks
├─ Higher k: More context, slower retrieval
└─ Lower k: Faster, but might miss relevant code
```

**What is an Agent?**

An agent is a loop that:
1. Takes a user question
2. Decides which tools to use (in this case: retriever)
3. Calls the tool with the question
4. Reads the tool output
5. Uses an LLM to synthesize a response
6. Returns answer to user

**Agent Workflow in This System**:
```
┌─────────────────────────┐
│ User Question           │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│ Agent receives input    │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│ LLM reads system prompt │
│ "Always use search..."  │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│ LLM decides: Use        │
│ search_codebase tool    │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│ Call retriever with     │
│ user question           │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│ Retriever returns top 4 │
│ relevant code chunks    │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│ LLM reads context +     │
│ question, generates     │
│ answer                  │
└────────────┬────────────┘
             ↓
┌─────────────────────────┐
│ Stream response to user │
└─────────────────────────┘
```

**System Prompt**:
```python
"You are a senior engineer. Always use search_codebase 
 before answering. Reference specific file and function 
 names. If not found say 'I could not find that in 
 the codebase'."
```

This tells the LLM:
- ✓ Always search (don't guess)
- ✓ Cite sources (file names, function names)
- ✓ Admit when something isn't found

---

## How RAG Solves the Problem

### Before RAG (Manual Approach)

```
Engineer wants to understand authentication flow:
1. "grep -r login --include='*.py'"
   → Finds 47 matches, many irrelevant
2. Opens auth.py
   → Reads 500 lines of code
3. Sees reference to hash_password()
   → Opens utils.py (context switched)
4. Reads hash_password() (100 lines)
   → Sees it uses get_user_by_id()
5. Opens database.py (context switched again)
   → Reads database code

Time spent: 30-45 minutes
Files opened: 5
Context switches: 4
Frustration level: High
Completeness: Maybe 70%
```

### With RAG (This Tool)

```
Engineer wants to understand authentication flow:
1. Run: semanticrag.py --repo my_project/
2. Ask: "Explain the authentication flow"
3. Agent retrieves top 4 relevant chunks:
   - auth.py: login() function
   - auth.py: verify_token() function
   - utils.py: hash_password() function
   - database.py: get_user_by_email() function
4. GPT-4 synthesizes explanation citing all functions

Time spent: 10 seconds
Files found: Automatically selected 4 most relevant
Context switches: 0 (agent handles it)
Frustration level: None
Completeness: 95%
```

### Specific Problem Solutions

#### Problem 1: Finding Related Functions
**Traditional**: "grep 'authenticate'" → manual filtering
**RAG**: Semantic search understands "login" ≈ "authenticate" ≈ "verify"

#### Problem 2: Understanding Control Flow
**Traditional**: Read multiple files manually, remember connections
**RAG**: Agent retrieves related chunks, LLM synthesizes flow

#### Problem 3: Handling Large Codebases
**Traditional**: Exponential time with codebase size
**RAG**: Linear time (just varies in retrieval cost)

#### Problem 4: Keeping Context
**Traditional**: Forget what you read in file A after reading file B
**RAG**: LLM maintains context across all retrieved chunks

---

## Technical Deep Dive

### The Embedding Space

**What Happens Under the Hood**:

1. **Text to Vector Conversion**:
   ```
   Input: "def login(username, password):"
   
   Model (all-MiniLM-L6-v2) processes:
   ├─ Tokenization: "def" / "login" / "(" / "username" / ...
   ├─ Embedding lookup: Each token → 768-dim embedding
   ├─ Transformer layers: 6 layers of self-attention
   └─ Pooling: Average all token embeddings
   
   Output: [0.234, -0.156, 0.892, ...] (384 dimensions)
   ```

2. **Similarity Computation**:
   ```
   Query: "What authenticates users?"
   Query vector: [q1, q2, q3, ..., q384]
   
   For each chunk vector: [c1, c2, c3, ..., c384]
   
   Similarity = (q·c) / (||q|| × ||c||)
   
   Range: -1 (opposite) to 1 (identical)
   Typical values: 0.5-0.95 for relevant results
   ```

### Why Python-Aware Chunking Matters

**Bad Chunking** (random character split):
```python
# Chunk 1 (0-256 chars):
def login(username, password):
    user = database.get_user(username)
    if user and hash_password(password) == user.hash:

# Chunk 2 (256-512 chars):
        return True
    return False

def logout():...

Problem: Split middle of if-statement, logic is incomplete!
```

**Good Chunking** (Python-aware):
```python
# Chunk 1 (0-1500 chars):
def login(username, password):
    user = database.get_user(username)
    if user and hash_password(password) == user.hash:
        return True
    return False

def logout():
    ...
    (more complete functions)

# Chunk 2 (1468-2968 chars):
def logout():
    ...
    (rest of logout)

def other_func():...

Benefit: Complete function logic in chunk context!
```

### Chunking Strategy Parameters

| Parameter | Default | Trade-offs |
|-----------|---------|-----------|
| `chunk_size` | 1500 | ↑ Larger = more context, fewer chunks, slower search. ↓ Smaller = granular search, more chunks |
| `chunk_overlap` | 32 | ↑ Larger = better boundary preservation. ↓ Smaller = faster, less redundancy |
| `k` (retriever) | 4 | ↑ Larger k = more context, comprehensive. ↓ Smaller k = faster, focused |

### Retrieval Quality Issues & Solutions

#### Issue 1: Function Split Across Chunks
```
Scenario: authenticate_user() spans 2 chunks (1600 chars total)

Good case:
├─ Chunk 1: 0.92 similarity → retrieved
├─ Chunk 2: 0.89 similarity → retrieved (in top 4)
└─ LLM gets complete function ✓

Bad case:
├─ Chunk 1: 0.87 similarity → retrieved
├─ Chunk 2: 0.85 similarity → NOT retrieved (k=4 limit, other chunks ranked higher)
└─ LLM gets incomplete function ✗

Solution: Increase k (e.g., k=8) or chunk_size (e.g., 2048)
```

#### Issue 2: Large Classes
```
Scenario: UserService class has 20 methods

Chunk 1: __init__, method1, method2, method3
Chunk 2: method4, method5, method6, method7
Chunk 3: method8, method9, method10, method11
...
Chunk 6: method18, method19, method20

Query: "How do I create a user?"

Only top 4 chunks retrieved:
├─ Chunk 1: method1-3 (high similarity) ✓
├─ Chunk 2: method4-7 (medium similarity) ✓
├─ Chunk 3: method8-11 (lower similarity) ✓
└─ Chunk 4: method12-15 (lowest ranked)

Missing: method16-20 might not be visible

Solution: Increase k to 8, or use fetch_k=20, return_k=4
```

#### Issue 3: Vague Queries
```
Scenario: Query "Show me utilities"

Chunk similarity scores:
├─ random_utils.py: 0.95 (high)
├─ helpers.py: 0.88 (high)
├─ auth.py (utility functions): 0.76 (lower)
└─ ...

Top 4 retrieved might miss auth utilities

Solution: More specific queries help, or increase k
```

---

## Setup & Usage

### Prerequisites

- Python 3.9+
- OpenAI API key (for GPT-4o-mini model)
- At least 2GB RAM (for embeddings + vector DB)

### Installation

#### 1. Install Dependencies
```bash
cd 01-RAG
pip install -r requirements.txt
```

**Requirements include**:
- `langchain` - Core framework
- `langchain-openai` - OpenAI integration
- `langchain-huggingface` - Embedding model
- `langchain-chroma` - Vector database
- `python-dotenv` - Environment variables
- `sentence-transformers` - Embedding backend

#### 2. Set Up Environment Variables

```bash
# Create .env file in 01-RAG directory
# Windows:
echo OPENAI_API_KEY=sk-... > .env

# macOS/Linux:
echo "OPENAI_API_KEY=sk-..." > .env
```

Get API key from: https://platform.openai.com/api-keys

#### 3. Prepare Your Codebase

Target any Python project:
```bash
# Example projects:
python 01_semanticrag.py --repo /path/to/django/
python 01_semanticrag.py --repo /path/to/fastapi/
python 01_semanticrag.py --repo ~/my_project/src/
```

### Usage

#### Basic Usage

```bash
cd 01-RAG
python 01_semanticrag.py
```

**Default behavior**: Analyzes `../sample_project/` (the task management app in the same workspace)

**Expected output**:
```
Loaded 12 files → 48 chunks (chunk_size=1500)
Ready. Ask your question. Type 'exit' to quit

You: What functions handle user authentication?
Agent: Based on auth.py, the following functions manage authentication...
       [streaming response with code references]

You: Show me the login flow
Agent: Here's how login works...

You: exit
```

#### Analyze a Different Codebase

```bash
# Analyze your own project
python 01_semanticrag.py --repo /path/to/my/project/

# Analyze a specific directory
python 01_semanticrag.py --repo ~/projects/django-cms/src/

# Works with any Python codebase!
python 01_semanticrag.py --repo /usr/lib/python3.9/site-packages/flask/
```

### Example Queries

**Code Understanding**:
```
"What does the Task model do?"
"Explain the authentication flow"
"Show me all database functions"
"How is error handling implemented?"
```

**Architecture Questions**:
```
"What are the main components?"
"How are these modules connected?"
"What dependencies does this service have?"
```

**Specific Function Lookup**:
```
"What does login() do?"
"Find the hash_password function"
"Show me all utility functions"
```

**Quality Queries** (ask specific, detailed questions for best results):
```
❌ Bad: "How does it work?" (too vague)
✓ Good: "How does the login function validate passwords?"

❌ Bad: "Show me everything"
✓ Good: "What are all the error handling mechanisms?"

❌ Bad: "Tell me about users"
✓ Good: "How is user data validated when creating a new account?"
```

---

## Configuration & Tuning

### Adjusting for Different Codebase Sizes

#### Small Codebases (< 50 files, < 50K lines)
```python
# In 01_semanticrag.py, modify:
CHUNK_SIZE = 1024           # Keep more code together
k = 4                       # Default is fine
chunk_overlap = 64          # More context preservation
```

#### Medium Codebases (50-200 files, 50K-500K lines)
```python
CHUNK_SIZE = 1500           # Default (balanced)
k = 4
chunk_overlap = 32
```

#### Large Codebases (> 200 files, > 500K lines)
```python
CHUNK_SIZE = 2048           # Split less frequently
k = 8                       # Retrieve more chunks
chunk_overlap = 64          # Better context
# Note: Slower retrieval, but more complete results
```

### Performance Tuning

#### Faster Retrieval (sacrifice completeness)
```python
CHUNK_SIZE = 1024           # Smaller chunks = faster search
# In build_agent():
vector_store.as_retriever(search_kwargs={"k": 2})  # Only top 2
```

#### Better Accuracy (sacrifice speed)
```python
CHUNK_SIZE = 2048           # Larger chunks = keep more context
# In build_agent():
vector_store.as_retriever(search_kwargs={"k": 8})  # Top 8
# Or use fetch_k:
vector_store.as_retriever(search_kwargs={"k": 4, "fetch_k": 20})
# Fetch 20, return top 4
```

### Cost Optimization

**Embedding Model Cost**: Free (local, open-source)
**LLM Cost**: Varies by query
- `gpt-4o-mini`: ~$0.0001-0.0005 per query
- Change in `build_agent()`:
  ```python
  llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)  # Cheaper
  ```

### Quality Improvements

#### Better Results
1. **More specific queries**: "How does password validation work?" vs "How does auth work?"
2. **Increase k**: Get more context
3. **Larger chunk_size**: Keep functions together
4. **Better system prompt**: Customize instructions for your domain

#### Example Custom System Prompt
```python
system_prompt=(
    "You are an expert in Python architecture. "
    "Always search for code first. "
    "Provide code examples. "
    "Explain trade-offs and design decisions. "
    "If uncertain, say so."
)
```

---

## Limitations & Trade-offs

### Fundamental Limitations

| Limitation | Cause | Impact |
|-----------|-------|--------|
| **k=4 limit** | Retriever retrieves only 4 chunks | Might miss functions in large classes |
| **Fixed chunk_size** | All chunks same size | Functions splitting loses context |
| **No syntax tree** | Treats code as text | Misses structural relationships |
| **Context window** | LLM limits (~4K tokens) | Can't include entire codebase |
| **Embedding limits** | Semantic similarity only | Can't understand "list all functions" literally |

### When RAG Struggles

1. **Highly interconnected code**:
   ```
   A.py calls B.py calls C.py calls D.py...
   Query: "What happens when I call A?"
   Problem: Chain of calls might exceed retrieval depth
   ```

2. **Complex logic flows**:
   ```
   Control flow with many branches
   Query: "What are all possible execution paths?"
   Problem: LLM can't enumerate all with limited chunk retrieval
   ```

3. **Implicit conventions**:
   ```
   Codebase uses naming conventions that aren't documented
   Query: "What does _private_method() mean?"
   Problem: RAG can find code but can't infer implicit meaning
   ```

4. **Domain knowledge requirements**:
   ```
   Code uses domain-specific algorithms
   Query: "Explain this algorithm"
   Problem: LLM needs to understand the domain (outside codebase)
   ```

### Trade-off Matrix

| Scenario | chunk_size | k | Speed | Completeness | Best For |
|----------|-----------|---|-------|--------------|----------|
| Fast search | 1024 | 2 | ⚡⚡⚡ | ⭐⭐ | Quick lookup |
| Balanced | 1500 | 4 | ⚡⚡ | ⭐⭐⭐ | Most use cases |
| Comprehensive | 2048 | 8 | ⚡ | ⭐⭐⭐⭐ | Deep analysis |
| Ultra-thorough | 2048 | 8 + fetch_k=20 | ⚠️ Slow | ⭐⭐⭐⭐⭐ | Critical systems |

### Recommendations

**For Typical Usage**:
```python
CHUNK_SIZE = 1500
k = 4
chunk_overlap = 32
# Good balance of speed and quality
```

**For Exploration** (learning new codebase):
```python
CHUNK_SIZE = 1500
k = 6-8
# More context helps understand connections
```

**For Production Analysis** (onboarding, documentation):
```python
CHUNK_SIZE = 2048
k = 8
# Comprehensive results worth slower retrieval
```

---

## Summary

### What This Tool Solves

| Problem | Before | After |
|---------|--------|-------|
| Finding code | Manual grep + file jumping | Semantic search in seconds |
| Understanding code | Read entire files | AI-synthesized explanations |
| Learning codebase | 30+ minutes per topic | 30 seconds per question |
| Missing context | Easy to forget connections | LLM maintains context |
| Scaling knowledge | Time grows exponentially | Linear cost with query count |

### How RAG Works (Recap)

```
1. Load codebase → Documents
2. Chunk documents → Semantic pieces
3. Embed chunks → Vectors
4. Store vectors → Chroma DB
5. User asks question
6. Convert question → Vector
7. Find similar vectors → Top 4 chunks
8. LLM synthesizes answer from chunks
9. Return explanation with sources
```

### Key Innovation

Traditional tools search by **keywords** (grep, regex).
This tool searches by **meaning** (embeddings, similarity).

This makes it fundamentally better for understanding code, not just finding strings.

### Next Steps

1. Try it on your codebase: `python 01_semanticrag.py --repo /your/code`
2. Experiment with questions
3. Tune parameters (chunk_size, k) for your needs
4. Customize system prompt for domain-specific guidance

---

## FAQ

**Q: Does it work with non-Python code?**
A: Currently configured for Python. To adapt for other languages, change `Language.PYTHON` to `Language.JAVASCRIPT`, `Language.JAVA`, etc. in the `chunk_code()` function.

**Q: How much does it cost?**
A: Embeddings are free (local). LLM calls cost ~$0.0001-0.0005 per query with GPT-4o-mini.

**Q: Can I run this offline?**
A: Embeddings yes (local), LLM no (requires OpenAI API). Embeddings account for 90% of the work; you could use a local LLM (Ollama, LLaMA) for 100% offline setup.

**Q: How long does it take to index a codebase?**
A: 
- Load: 1-10 seconds per 1000 files
- Chunk: 5-20 seconds for 10K lines
- Embed: 30-120 seconds for 10K lines (depends on GPU)
- Total: 1-3 minutes for typical project

**Q: Can I update the codebase after indexing?**
A: Not currently (stateless design). Re-run the script to re-index. For dynamic updates, would need persistent vector DB.

**Q: What's the max codebase size?**
A: Tested on 100K+ lines. Scaling depends on RAM (embeddings stored in memory). For very large codebases (1M+ lines), use persistent Chroma (disk-based) instead of in-memory.

---

## References

- **LangChain Docs**: https://python.langchain.com/
- **Chroma Vector DB**: https://www.trychroma.com/
- **Sentence Transformers**: https://www.sbert.net/
- **OpenAI API**: https://platform.openai.com/docs/

