# OpsFlo AI Developer Intern Assignment

# Overview
My implementation for the OpsFlo AI Developer Intern technical assessment.

## My Selected task
**Task 4: Retrieval-Based AI Assistant (RAG)**, in `task-4-rag-assistant/`

The **Farm Maintenance Copilot** answers questions about tractors, irrigation pumps and crop sprayers using only a document knowledge base, and shows the chunks behind each answer.

## Features
- Retrieval from 5 self-created maintenance documents
- Answers with citations like [1]
- Safety text quoted directly from the safety document
- Refusal when the documents do not cover a question
- Retrieved chunks shown on screen and logged to JSON
- Dashboard of unanswered questions (documentation gaps)

## Technologies
| Purpose | Tool |
|---|---|
| Language | Python |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| LLM | Groq API (OpenAI-compatible) |
| Web page | Streamlit |

## How it works
```mermaid
flowchart LR
    A[Documents] --> B[Chunking] --> C[Embeddings] --> D[(ChromaDB)]
    Q[Question] --> R[Retrieval] --> D
    R --> L[LLM] --> O[Answer and chunks]
```

## Project structure
```
task-4-rag-assistant/
├── main.py              # web page and dashboard
├── document_loader.py   # reads documents
├── chunking.py          # splits into chunks
├── embeddings.py        # embedding model
├── vector_store.py      # ChromaDB storage
├── retriever.py         # search and logging
├── llm_handler.py       # relevance check and LLM answer
├── documents/
├── sample_inputs/
├── sample_outputs/
├── requirements.txt
└── README.md
documentation/           # assumptions, trade-offs, improvements, architecture
```

## Prerequisites
- Python 3.10 or newer
- Git
- A Groq API key

## Installation
```bash
git clone <repository-url>
cd <repository-folder>/task-4-rag-assistant
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Environment configuration
Copy `.env.example` to `.env` and add your key:
```
LLM_API_KEY=your_key_here
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
MIN_SCORE=0.32
SAFETY_MIN_SCORE=0.25
```

## How to run
```bash
streamlit run main.py
```
The first run downloads the embedding model and builds the index.

## Sample input and output
| Input | Expected behaviour |
|---|---|
| Why is my tractor engine overheating? | Answer with citations, safety text and retrieved chunks |
| How do I start an irrigation pump? | Steps from the operating procedures |
| Who invented the telephone? | "The knowledge base does not have enough information to answer this." |

Real outputs are in `task-4-rag-assistant/sample_outputs/`.

## Testing
Ask the normal and edge-case questions in `task-4-rag-assistant/sample_inputs/questions.md`. Check that each answer matches its retrieved chunks, and that edge cases are refused.

## Assumptions and trade-offs
See the `documentation/` folder.

## Limitations and future improvements
- Sample documents only, not manufacturer manuals
- Text files only; PDF support would be next
- Answers should be checked before acting on them
- Add hybrid search, a larger evaluation set and authentication