# Agentic RAG — Medical Context

An agentic Retrieval-Augmented Generation (RAG) pipeline built with **LangGraph**, **ChromaDB**, and **Groq**. The system routes a user's medical question to one of three sources — a medical Q&A knowledge base, a medical device manuals knowledge base, or a live web search (via Tavily) — checks whether the retrieved context is actually relevant, retries if needed, and then generates a final answer.

## How it works

```
START → Router → (Retrieve_QnA | Retrieve_Device | Web_Search)
                              │
                              ▼
                    Relevance_Checker
                       │           │
                     "Yes"        "No" (loops back to Web_Search, max 3 tries)
                       │
                       ▼
                    Augment → Generate → END
```

- **Router** — an LLM call decides which of the 3 sources best fits the question
- **Retrieve_QnA / Retrieve_Device** — semantic search over local ChromaDB collections
- **Web_Search** — live web search via the Tavily API
- **Relevance_Checker** — an LLM call grades whether the retrieved context actually answers the question
- **Augment / Generate** — builds the final prompt and generates the answer

## Requirements

- Python 3.12+
- A free [Groq](https://console.groq.com) API key (used for all LLM calls)
- A free [Tavily](https://tavily.com) API key (used for web search)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or plain `pip`

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/agentic-rag-medical.git
cd agentic-rag-medical
```

### 2. Install dependencies

Using `uv` (recommended):
```bash
uv sync
```

Or using plain `pip`:
```bash
pip install -r requirements.txt
```

### 3. Download the datasets

This project uses two datasets from Kaggle. They are **not included** in this repo — download them yourself and place them in the project's `data/` folder.

| File | Source |
|---|---|
| `train.csv` | [Comprehensive Medical Q&A Dataset](https://www.kaggle.com/datasets/thedevastator/comprehensive-medical-q-a-dataset) |
| `medical_device_manuals_dataset.csv` | [Global Medical Device Manuals Dataset 2025](https://www.kaggle.com/datasets/pratyushpuri/global-medical-device-manuals-dataset-2025) |

After downloading and unzipping, your project folder should look like:
```
agentic-rag-medical/
├── data/
│   ├── train.csv
│   └── medical_device_manuals_dataset.csv
├── AGENTIC_RAG_MEDICALCONTEXT.ipynb
├── requirements.txt
├── README.md
└── .env.example
```

> If your CSVs land somewhere else after unzipping, just move/rename them to match the paths above, or update the `pd.read_csv(...)` paths in the notebook to match your folder structure.

### 4. Set up your API keys

Copy the example env file and fill in your own keys:
```bash
cp .env.example .env
```

Then open `.env` and add your real keys:
```
GROQ_API_KEY=gsk_your-real-key-here
TAVILY_API_KEY=tvly-your-real-key-here
```

- Get a free Groq key at https://console.groq.com
- Get a free Tavily key at https://tavily.com

### 5. Open and run the notebook

Open `AGENTIC_RAG_MEDICALCONTEXT.ipynb` in VS Code, Jupyter, or Google Colab, select the correct Python environment/kernel (the one created by `uv sync` or your pip install), and run all cells from top to bottom.

The first run will build a local ChromaDB vector store in `./chroma_db` from the two datasets — this may take a minute.

## Notes

- The vector store (`chroma_db/`) and your `.env` file are intentionally excluded from git via `.gitignore` — everyone who clones this repo builds their own local copy from the datasets above.
- The pipeline uses `llama-3.1-8b-instant` via Groq's OpenAI-compatible API for all LLM calls (routing, relevance checking, and answer generation). You can swap this for any other Groq-supported model by changing the `model=` parameter in `get_llm_response`.