# HireFlow — Modular Resume RAG System

HireFlow is a Retrieval-Augmented Generation (RAG) application built for HR teams.
It lets you search through candidate resumes using natural language and have a follow-up conversation about the results.

---

## How to Run

```bash
# Step 1 — Activate the project virtual environment
.hire_env\Scripts\activate          # Windows
# source .hire_env/bin/activate     # macOS / Linux

# Step 2 — Install dependencies
pip install -r requirements.txt

# Step 3 — Run the app (always from the project_2-HIRE-FLOW/ folder)
streamlit run streamlit/app.py
```

---

## Folder Structure

```
project_2-HIRE-FLOW/
│
├── streamlit/
│   └── app.py
│
├── config/
│   └── settings.py
│
├── models/
│   └── resume.py
│
├── retrieval/
│   ├── query_expander.py
│   ├── hybrid_search.py
│   └── reranker.py
│
├── prompt/
│   ├── loader.py
│   └── prompt.yaml
│
├── chain/
│   ├── retrieval_chain.py
│   └── qa_chain.py
│
├── memory/
│   └── session.py
│
├── agent/
│   └── handler.py
│
├── tfidf_vectorizer.pkl
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

Each folder also contains an `__init__.py` so Python treats it as a package.

---

## Folder by Folder Explanation

---

### `streamlit/` — The User Interface

**File:** `app.py`

This is the only file the user directly interacts with. It contains:
- Sidebar navigation (Main Page, Chat, New Session)
- Resume upload section — reads PDFs with `pypdf`, builds a message, calls the agent
- Candidate search section (UI scaffold)
- Chat interface that sends messages to the agent and displays replies

**Key rule:** This file contains ZERO business logic.
It only calls one function — `handle_user_message()` from `agent/handler.py`.
If you ever want to switch from Streamlit to a different frontend (React, FastAPI, etc.),
you only replace this folder. Everything else stays the same.

**What you can add in the future:**
- `pages/upload.py` — a dedicated page for uploading and indexing new resumes
- `pages/search.py` — a dedicated search results page with filters and sorting
- `pages/analytics.py` — dashboard showing how many resumes were reviewed, top skills found
- `components/resume_card.py` — a reusable UI card to display one candidate's details
- Dark mode toggle, custom branding, logo

---

### `config/` — All Settings in One Place

**File:** `settings.py`

Stores every configurable value in the project:

```python
OPENAI_API_KEY     = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY   = os.getenv("PINECONE_API_KEY")
RESUME_INDEX_NAME  = "resume-hybrid-index"
TFIDF_PATH         = "tfidf_vectorizer.pkl"
PROMPT_PATH        = "prompt/prompt.yaml"
DENSE_MODEL_NAME   = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL_NAME  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME     = "gpt-5.1"
```

**Key rule:** No hardcoded values anywhere else in the codebase.
If a value might ever change, it lives here.
Changing the LLM model? One line change in `settings.py`.

**What you can add in the future:**
- `settings_dev.py` vs `settings_prod.py` — different configs per environment
- `logging_config.py` — configure log levels, log file paths
- Timeout values, retry limits, max chunk size for ingestion
- Feature flags (e.g. `ENABLE_RERANKING = True`)

---

### `models/` — Data Shapes and Contracts

**File:** `resume.py`

Defines what a resume response must look like using Pydantic:

```python
class ResumeItem(BaseModel):
    resume_id:       str
    filename:        Optional[str]
    link:            Optional[str]
    jd_relevance:    float          # 0 = not relevant, 1 = perfect fit
    profile_summary: str
    key_skills:      List[str]
    risks_or_flags:  List[str]

class ResumeResponse(BaseModel):
    query:   str
    resumes: List[ResumeItem]

resume_parser = PydanticOutputParser(pydantic_object=ResumeResponse)
```

**Key rule:** Any file that needs to know the shape of data imports from here.
Pydantic automatically validates the data — if the LLM returns something unexpected,
it raises a clear error instead of silently breaking.

**What you can add in the future:**
- `candidate.py` — full candidate profile model (education, experience, projects)
- `job.py` — job description input model with validation
- `search_request.py` — model for the search form inputs (title, skills, top_k)
- `feedback.py` — model for HR feedback on shortlisted candidates

---

### `retrieval/` — Finding the Right Resumes

This folder contains the three steps of the search pipeline.
Each step is a separate file so they can be swapped independently.

---

**File:** `query_expander.py`

Takes the user's original query and asks the LLM to rewrite it in 3 different ways.
The original + 3 rewrites are joined into one string and used for search.

```python
def multi_query_ext(user_query):
    # LLM generates 3 variations
    # Returns: original_query + "\n" + three_variations
```

Why: A single query might miss resumes that use different terminology.
For example "software engineer" might miss "developer" or "programmer".
Multi-query expansion improves recall.

**What you can add in the future:**
- HyDE (Hypothetical Document Expansion) — generate a fake ideal resume and search with it
- Synonym expansion using a skills taxonomy (e.g. "ML" → "machine learning", "AI")
- Query classification — detect if the user is searching by role, skill, or experience level

---

**File:** `hybrid_search.py`

Searches Pinecone using two signals combined:
- **Dense search** (semantic) — `sentence-transformers/all-MiniLM-L6-v2`, finds conceptually similar resumes, weighted by `(1 - alpha)`
- **Sparse search** (keyword) — TF-IDF vectorizer loaded from `tfidf_vectorizer.pkl`, finds exact keyword matches, weighted by `alpha`

The default `alpha = 0.5` gives equal weight to both signals.
Returns the top 8 matches with `id`, `score`, `preview` (first 120 words), and `metadata`.

Why: Pure semantic search misses exact skill keywords. Pure keyword search misses paraphrases.
Hybrid gives the best of both.

**What you can add in the future:**
- `semantic_search.py` — dense-only search as an alternative mode
- `keyword_search.py` — TF-IDF only for strict skill matching
- Metadata filters — filter by years of experience, location, education before vector search
- Namespace support — search within a specific company or department's resume pool

---

**File:** `reranker.py`

Takes the top results from hybrid search and re-scores them using a CrossEncoder model
(`cross-encoder/ms-marco-MiniLM-L-6-v2`).

CrossEncoder reads both the query and the resume preview together and gives a more accurate
relevance score. Results are sorted by `rerank_cross_score` (highest first).

Why: Vector search scores are approximate. CrossEncoder is slower but more accurate.
We use it only on the top 8 results (not all resumes) to keep it fast.

**What you can add in the future:**
- Try different CrossEncoder models for better accuracy
- Add a score threshold — only return candidates above a minimum relevance score
- Cohere Rerank API as a cloud-based alternative to local CrossEncoder

---

### `prompt/` — Instructions to the LLM

**Files:** `loader.py` and `prompt.yaml`

`prompt.yaml` — contains the actual instruction text sent to the LLM.
It tells the LLM to shortlist resumes from the context, copy `resume_id`, `filename`, and `link`
exactly as provided, score `jd_relevance` by keyword overlap, and return only valid JSON.

`loader.py` — reads the YAML file and fills in the variables:

```python
def load_prompt(path=PROMPT_PATH) -> dict:
    # reads prompt.yaml, returns cfg dict with "template" and "vars" keys

def render_prompt(cfg, query, sources) -> str:
    # fills {query}, {sources}, {format_instructions} into the template
    # format_instructions comes from resume_parser.get_format_instructions()
```

**Key rule:** The prompt text lives in a YAML file, not in Python code.
Non-technical people (HR managers, product managers) can edit the prompt
without touching any Python.

**What you can add in the future:**
- `prompt_v2.yaml` — test a new prompt without breaking the current working one
- `summarizer.yaml` — a separate prompt for generating a one-page candidate summary
- `comparison.yaml` — prompt for comparing two candidates side by side
- A/B testing — randomly use prompt_v1 or prompt_v2 and compare output quality

---

### `chain/` — The Pipeline

This folder wires all the individual pieces together into an end-to-end flow.

---

**File:** `retrieval_chain.py`

The first-turn pipeline built with LangChain `RunnableLambda`. Each `.assign()` adds a new
key to the shared dict and passes it to the next step:

```
user_input
    → _start()                  → {"query": user_input}
    → multi_query_ext(query)    → {"multi_query": ...}
    → hybrid_query(multi_query) → {"results": [...8 matches...]}
    → reranker_crossencoder()   → {"re_ranked_results": [...sorted...]}
    → load_prompt(PROMPT_PATH)  → {"prompt_temp": cfg_dict}
    → render_prompt(...)        → {"render_prompt": filled_string}
    → llm.invoke(render_prompt) → {"output": LLM message}
    → _extract_answer(output)   → {"answer_raw": json_string}
    → resume_parser.parse()     → {"answer_parsed": ResumeResponse}
```

**What you can add in the future:**
- Add a fallback step — if LLM output fails to parse, retry with a simpler prompt
- Add logging at each step to track latency and debug issues
- Add a caching layer — cache results for identical queries to save API costs

---

**File:** `qa_chain.py`

The follow-up conversation chain. After the first search, the user can ask follow-up questions
like "Which candidate has the most Python experience?" or "Tell me more about candidate 3."

```python
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "...Use ONLY the Resume JSON as ground truth...\n{resume_json}"),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])

resume_qa_chain = RunnableLambda(_prep_qa_inputs) | qa_prompt | llm | StrOutputParser()

qa_agent = RunnableWithMessageHistory(
    resume_qa_chain,
    get_history,
    input_messages_key="question",
    history_messages_key="history",
)
```

`_prep_qa_inputs()` formats the dict: extracts `initial_query` from the saved resume JSON,
serialises the resume data to a JSON string, and passes through `question` and `history`.

`RunnableWithMessageHistory` automatically appends every user + assistant turn to the session's
`ChatMessageHistory` in `memory/session.py`.

**What you can add in the future:**
- Tool calling — let the agent fetch live data (LinkedIn profile, GitHub repos)
- Structured actions — "Schedule an interview with this candidate" → triggers calendar API
- Confidence scoring — flag answers where the LLM is uncertain

---

### `memory/` — Session and Chat Memory

**File:** `session.py`

Manages two in-memory Python dicts:

```python
_session_store = {}   # session_id → parsed ResumeResponse dict (resume data)
_history_store = {}   # session_id → ChatMessageHistory (chat turns)
```

Functions:

| Function | Purpose |
|---|---|
| `save_session(id, data)` | Store parsed resume dict after first query |
| `get_session(id)` | Retrieve resume dict for follow-up questions |
| `session_exists(id)` | Check whether this is a first or follow-up message |
| `get_history(id)` | Return (or create) a `ChatMessageHistory` for the session |

Data is lost when the app restarts — no persistence by default.

**What you can add in the future:**
- Redis — persist sessions across app restarts and support multiple users simultaneously
- PostgreSQL / SQLite — store sessions in a database for analytics and audit trail
- Session expiry — automatically clear sessions older than 30 minutes to save memory
- Session restore — let users return to a previous conversation by sharing a session ID

---

### `agent/` — The Main Entry Point

**File:** `handler.py`

Contains one function: `handle_user_message(user_input, session_id=None)`.
This is the only function the Streamlit UI calls.

```python
def handle_user_message(user_input, session_id=None):

    if session_id is None:
        session_id = str(uuid.uuid4())   # new unique ID for this session

    if not session_exists(session_id):
        # FIRST MESSAGE — run the full retrieval pipeline
        out    = final_chain.invoke(user_input)
        parsed = out["answer_parsed"]
        save_session(session_id, parsed.model_dump())
        # build human-readable shortlist string and return it

    else:
        # FOLLOW-UP MESSAGE — run the QA agent with memory
        response = qa_agent.invoke(
            {"question": user_input, "resume_json": get_session(session_id)},
            config={"configurable": {"session_id": session_id}}
        )
        return {"session_id": session_id, "response": response}
```

**Key rule:** The UI never makes business decisions.
The agent is the brain — it coordinates everything.
The UI just passes the message and shows the reply.

**What you can add in the future:**
- `router.py` — detect user intent (search, upload, general question) and route to different chains
- Guardrails — detect off-topic questions and return a polite fallback message
- Rate limiting — prevent a single session from making too many LLM calls
- Multi-agent setup — one agent for search, one for Q&A, one for candidate comparison

---

## How to Read the Entire Codebase — File by File Flow

This section explains exactly how to walk through the code from start to finish,
which file calls which, and what gets passed between them.

---

### STEP 0 — App Starts

**Entry point:** `streamlit run streamlit/app.py`

The very first thing `app.py` does is add the project root to Python's module search path:

```python
# streamlit/app.py — top of file
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
```

This is why all imports like `from agent.handler import ...` work correctly without installing
the package.

Then it imports the agent:

```python
from agent.handler import handle_user_message
```

At this point Python loads `agent/handler.py`, which loads `chain/retrieval_chain.py` and
`chain/qa_chain.py`, which load everything else. By the time the UI appears, all models and
connections are already initialised (SentenceTransformer, CrossEncoder, Pinecone client).

---

### STEP 1 — Config is Loaded First (by everything)

**File:** `config/settings.py`

Every other file that needs an API key, model name, or file path imports from here.

```python
from config.settings import OPENAI_API_KEY, LLM_MODEL_NAME          # query_expander, qa_chain
from config.settings import PINECONE_API_KEY, RESUME_INDEX_NAME, \
                            TFIDF_PATH, DENSE_MODEL_NAME             # hybrid_search
from config.settings import RERANK_MODEL_NAME                        # reranker
from config.settings import OPENAI_API_KEY, LLM_MODEL_NAME, \
                            PROMPT_PATH                              # retrieval_chain
```

`settings.py` calls `load_dotenv()` which reads the `.env` file and makes API keys available
via `os.getenv()`.

**Teaching point:** Config is always loaded first because everything depends on it.
It has no dependencies of its own — it is the foundation.

---

### STEP 2 — Models are Defined (shape of data)

**File:** `models/resume.py`

Defines the Pydantic models and the parser. Imported by:
- `chain/retrieval_chain.py` — to parse the LLM's raw JSON output
- `prompt/loader.py` — to get format instructions for the prompt

**Teaching point:** Define your data shapes early.
Every other file that touches resume data knows exactly what fields to expect.

---

### STEP 3 — User Types a Message

**File:** `streamlit/app.py` → `render_chat_page()`

```python
user_msg = st.chat_input("Ask about resumes...")

if user_msg:
    session_id = st.session_state.get("session_id")   # None on first message
    out = handle_user_message(user_msg, session_id=session_id)
    st.session_state.session_id = out["session_id"]
    bot_reply = out["response"]
```

The UI does three things:
1. Gets the current `session_id` (None if first message)
2. Calls `handle_user_message()` from `agent/handler.py`
3. Saves the returned `session_id` for future messages

The UI does NOT know about Pinecone, embeddings, or prompts.

---

### STEP 4 — Agent Decides What to Do

**File:** `agent/handler.py` → `handle_user_message()`

- `session_id is None` → generates a new UUID
- `not session_exists(session_id)` → **first message** → runs `final_chain`
- `session_exists(session_id)` → **follow-up** → runs `qa_agent`

**Teaching point:** The agent is the traffic controller.
It decides which chain to call based on whether this session is new or existing.

---

### STEP 5A — First Message → Retrieval Chain Runs

**File:** `chain/retrieval_chain.py`

`final_chain.invoke(user_input)` triggers a sequence of `.assign()` steps.

---

#### Step 5A-1 — Query Expansion

**File:** `retrieval/query_expander.py` → `multi_query_ext()`

```
INPUT:  "find me a Python developer with 5 years experience"
OUTPUT: "find me a Python developer with 5 years experience
         Looking for senior Python engineer with extensive experience
         Python programmer 5+ years backend development
         Experienced developer Python software engineering"
```

The original query + 3 LLM-generated variations are joined into one string.

**Calls:** OpenAI LLM via `langchain_openai.ChatOpenAI` (model: `gpt-5.1`)

---

#### Step 5A-2 — Hybrid Search

**File:** `retrieval/hybrid_search.py` → `hybrid_query()`

```
INPUT:  expanded query string from Step 5A-1
OUTPUT: list of up to 8 dicts — {id, score, preview, metadata}
```

1. **Dense (semantic):**
   - `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` encodes query → 384-dim vector
   - Scaled by `(1 - alpha)` = 0.5

2. **Sparse (keyword):**
   - TF-IDF vectorizer loaded from `tfidf_vectorizer.pkl`
   - Scaled by `alpha` = 0.5

Both vectors are sent together in a single Pinecone `.query()` call.
Each result's `preview` = first 120 words of the resume chunk text.

**Calls:** Pinecone index, SentenceTransformer model, TF-IDF pickle

---

#### Step 5A-3 — Reranking

**File:** `retrieval/reranker.py` → `reranker_crossencoder()`

```
INPUT:  query string + list of 8 results from Step 5A-2
OUTPUT: same results sorted by rerank_cross_score (descending)
```

CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores each `(query, preview)` pair
together, giving a more accurate relevance signal than vector similarity alone.

**Calls:** CrossEncoder model

---

#### Step 5A-4 — Prompt Building

**File:** `prompt/loader.py` → `load_prompt()` and `render_prompt()`

```
INPUT:  reranked results + expanded query
OUTPUT: complete prompt string ready to send to the LLM
```

`load_prompt(PROMPT_PATH)` reads `prompt/prompt.yaml` → returns a dict with `template` and `vars`.

`render_prompt(cfg, query, sources)` fills in:
- `{query}` — the expanded query
- `{sources}` — the reranked resume snippets
- `{format_instructions}` — Pydantic JSON schema (from `resume_parser.get_format_instructions()`)

**Calls:** `prompt/prompt.yaml`, `models/resume.py`

---

#### Step 5A-5 — LLM Call

Still inside `chain/retrieval_chain.py`:

```python
output = llm.invoke(render_prompt)
```

The complete prompt is sent to `gpt-5.1`.
The LLM reads all the resume snippets and the instructions and returns a JSON string.

**Calls:** OpenAI API

---

#### Step 5A-6 — Parse JSON Output

**File:** `models/resume.py` → `resume_parser.parse()`

```
INPUT:  raw JSON string from the LLM
OUTPUT: ResumeResponse Python object (query + list of ResumeItem)
```

Pydantic validates every field. If the LLM returns bad JSON, a clear error is raised here.

---

#### Step 5A-7 — Save to Session

Back in `agent/handler.py`:

```python
save_session(session_id, parsed.model_dump())
```

**File:** `memory/session.py` → `save_session()`

The parsed resume data is stored in `_session_store[session_id]` so follow-up questions
can use it without re-running the full search.

---

#### Step 5A-8 — Format and Return Response

`handler.py` builds a human-readable summary:

```
"Parsed 5 resumes.
Shortlisted resumes:
- Emily_Green_Resume.pdf (relevance = 0.92)
- John_Smith_Resume.pdf (relevance = 0.87)
..."
```

This string is returned to `streamlit/app.py` and displayed in the chat.

---

### STEP 5B — Follow-up Message → QA Chain Runs

**File:** `chain/qa_chain.py`

On the second, third, fourth message — `session_exists(session_id) = True` routes to `qa_agent`.

---

#### Step 5B-1 — Load Session Data and History

```python
resume_json = get_session(session_id)    # ResumeResponse dict saved in Step 5A-7
```

Chat history is automatically loaded by `get_history(session_id)` inside `RunnableWithMessageHistory`.

---

#### Step 5B-2 — Prepare QA Inputs

**File:** `chain/qa_chain.py` → `_prep_qa_inputs()`

Formats the inputs for the QA prompt:
- `question` — the user's follow-up message
- `resume_json` — full resume data serialised to JSON string
- `initial_query` — original search query extracted from the resume JSON
- `history` — previous messages in this session (injected by `RunnableWithMessageHistory`)

---

#### Step 5B-3 — QA Prompt + LLM

System prompt tells the LLM:
- "You are answering questions about candidate resumes"
- "Use ONLY the Resume JSON as ground truth"
- Here is the resume JSON and initial query
- Here is the chat history
- User asks: `{question}`

The LLM answers based on the already-retrieved resume data. No new Pinecone search happens.

---

#### Step 5B-4 — Save Message to History

`RunnableWithMessageHistory` automatically appends the user message and LLM reply
to `_history_store[session_id]` in `memory/session.py`.

The response string is returned to `streamlit/app.py` and displayed in the chat.

---

## The Big Picture — How Data Flows

```
User types a message in Streamlit
        ↓
streamlit/app.py  →  calls handle_user_message()
        ↓
agent/handler.py  →  decides: first query or follow-up?
        ↓
If first query:
    chain/retrieval_chain.py
        → retrieval/query_expander.py    (expand query with 3 LLM variations)
        → retrieval/hybrid_search.py     (dense + sparse search in Pinecone)
        → retrieval/reranker.py          (CrossEncoder rerank top 8 results)
        → prompt/loader.py               (load YAML template, render prompt)
        → OpenAI LLM (gpt-5.1)          (generate JSON response)
        → models/resume.py               (parse + validate JSON → ResumeResponse)
        → memory/session.py              (save parsed results to session)

If follow-up:
    chain/qa_chain.py
        → memory/session.py              (load saved resume data + chat history)
        → OpenAI LLM (gpt-5.1)          (answer question using resume context)
        → memory/session.py              (auto-save new message turn to history)
        ↓
Response returned to streamlit/app.py and displayed to user
```

---

## Import Map — Who Imports What

```
streamlit/app.py
    └── imports from → agent/handler.py

agent/handler.py
    ├── imports from → chain/retrieval_chain.py
    ├── imports from → chain/qa_chain.py
    └── imports from → memory/session.py

chain/retrieval_chain.py
    ├── imports from → retrieval/query_expander.py
    ├── imports from → retrieval/hybrid_search.py
    ├── imports from → retrieval/reranker.py
    ├── imports from → prompt/loader.py
    ├── imports from → models/resume.py
    └── imports from → config/settings.py

chain/qa_chain.py
    ├── imports from → memory/session.py
    └── imports from → config/settings.py

retrieval/query_expander.py
    └── imports from → config/settings.py

retrieval/hybrid_search.py
    └── imports from → config/settings.py

retrieval/reranker.py
    └── imports from → config/settings.py

prompt/loader.py
    ├── imports from → config/settings.py
    └── imports from → models/resume.py

memory/session.py
    └── no internal imports (only langchain_community library)

models/resume.py
    └── no internal imports (only pydantic + langchain_core)

config/settings.py
    └── no internal imports (reads .env file only)
```

**Teaching point:** Read the import map bottom-up.
`config/` and `models/` are at the bottom — they depend on nothing.
`streamlit/` is at the top — it depends on everything through the agent.
This is called a dependency tree and it should always flow in one direction.

---

## Environment Variables

Create a `.env` file in the `project_2-HIRE-FLOW/` root:

```
OPENAI_API_KEY=your_openai_key_here
PINECONE_API_KEY=your_pinecone_key_here
```

---

## Dependencies

Install with:

```bash
pip install -r requirements.txt
```

Key libraries used:

| Library | Purpose |
|---|---|
| `streamlit` | UI framework |
| `pinecone` | Vector database for resume storage and hybrid search |
| `sentence-transformers` | Dense embeddings (`all-MiniLM-L6-v2`) and CrossEncoder reranking |
| `scikit-learn` | TF-IDF sparse vectorizer |
| `numpy` | Vector arithmetic in hybrid search |
| `langchain` | Pipeline / chain orchestration |
| `langchain-openai` | OpenAI LLM integration (`ChatOpenAI`) |
| `langchain-community` | `ChatMessageHistory` for session memory |
| `langchain-core` | Base runnables, prompt templates, output parsers |
| `langchain-huggingface` | HuggingFace model integrations |
| `openai` | Underlying OpenAI API client |
| `pydantic` | Data validation and structured output parsing |
| `python-dotenv` | Load API keys from `.env` file |
| `PyYAML` | Load prompt templates from YAML files |
| `pypdf` | Extract text from uploaded PDF resumes |

---

## Key Concepts for Students

| Concept | Where to see it |
|---|---|
| Separation of concerns | Each folder has one job |
| Config in one place | `config/settings.py` |
| Data contracts | `models/resume.py` |
| Pipeline / chain pattern | `chain/retrieval_chain.py` |
| Hybrid search | `retrieval/hybrid_search.py` |
| Prompt engineering | `prompt/prompt.yaml` |
| Memory / session state | `memory/session.py` |
| Single entry point | `agent/handler.py` |
| Clean UI separation | `streamlit/app.py` |
