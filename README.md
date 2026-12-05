# 💬 oci-genai-chatbot

A clean, tested **Python chatbot** that answers your questions with **Oracle Cloud Infrastructure (OCI) Generative AI**. It can ground its answers in **your own documents** using **RAG (retrieval-augmented generation)**.

It has a **Streamlit** web UI with chat history, an editable system prompt, sliders for temperature and max tokens, document upload, and cited sources under every answer.
It uses the official **OCI Python SDK** (`GenerativeAiInferenceClient`): `chat` with an on-demand chat model, and `embed_text` with **Cohere Embed 4** for semantic search.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Oracle Cloud](https://img.shields.io/badge/Oracle%20Cloud-Generative%20AI-C74634?logo=oracle&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Cohere%20Embed%204-6E56CF)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## ✨ Features

**Chat**
- Multi-turn chat: the whole conversation is sent on every turn, so the model keeps context.
- Editable **system prompt**, plus **temperature** and **max tokens** sliders.
- Supports both OCI chat API formats:
  - `GENERIC` for Meta Llama, OpenAI gpt-oss, Google Gemini and xAI Grok
  - `COHERE` for Cohere Command (chosen automatically for `cohere.*` model ids)
- Token usage shown under each answer.

**RAG: chat with your documents**
- Upload **PDF, TXT or Markdown** files from the sidebar, or index a folder with `python ingest.py`.
- Documents are split into overlapping chunks and embedded with **`cohere.embed-v4.0`** on OCI.
- Chunks are stored in a small local vector index (NumPy, cosine similarity) that persists between runs.
- For each question, the **top-k** most similar passages go into the prompt, and the model **cites them as [1], [2]…**.
- A **📎 Sources** panel under every answer shows each passage with its file, page and similarity score.
- Re-uploading a file replaces its old chunks instead of duplicating them. Each embedding model has its own index, so vectors from different models never mix.

**Robustness**
- Configured through `.env`. No secrets live in the code or the repository.
- Clear error messages for missing config, wrong OCID, a missing IAM policy, a model that isn't available in the region, rate limits, unreadable PDFs and network problems.
- **Offline demo mode**: without OCI credentials, the app still runs. Retrieval works with a local hashing embedder, and answers quote the best-matching passages. No LLM is called, and a banner says so.
- **23 automated tests** (unit and Streamlit UI) that need no cloud account, run in CI with GitHub Actions.

## ☁️ Oracle services used

| Service | Purpose |
|---|---|
| **OCI Generative AI**: chat (on-demand) | Generates answers, e.g. `meta.llama-3.3-70b-instruct` |
| **OCI Generative AI**: embeddings (on-demand) | `cohere.embed-v4.0` turns document chunks and questions into vectors for RAG |
| **OCI Identity and Access Management (IAM)** | API-key authentication and the policy that allows Generative AI use |
| **OCI Compartments** | Where requests are authorized and billed |
| **OCI Python SDK** (`oci`) | `GenerativeAiInferenceClient`, request signing, retries |

## 🏗️ Architecture

```mermaid
flowchart LR
    U([👤 User]) -->|question| UI[Streamlit UI<br/>app.py]
    D[/📄 PDF · TXT · MD/] -->|upload or ingest.py| RAG

    subgraph App["Python app"]
        UI -->|1 · search question| RAG[KnowledgeBase<br/>rag.py]
        RAG <-->|chunks + vectors| VS[(Local vector index<br/>.vectorstore/)]
        UI -->|2 · history + top-k passages<br/>system prompt, temperature, max tokens| C[OCIChatClient<br/>oci_client.py]
        RAG -->|embed chunks / question| C
        CFG[config.py<br/>.env + ~/.oci/config] --> C
    end

    C -->|signed HTTPS| EP{{OCI Generative AI<br/>inference.generativeai.&lt;region&gt;.oci.oraclecloud.com}}
    IAM[(OCI IAM<br/>API key + policy)] -. authorizes .-> EP
    EP --> E[cohere.embed-v4.0<br/>embed_text]
    EP --> M[On-demand chat model<br/>chat]
    M -->|answer citing 1, 2…| C --> UI
```

**RAG flow**

```mermaid
sequenceDiagram
    participant User
    participant App as Streamlit app
    participant KB as Vector index
    participant OCI as OCI Generative AI
    Note over App,OCI: Ingestion (once per document)
    App->>App: read PDF/TXT/MD → chunks (1000 chars, 150 overlap)
    App->>OCI: embed_text(chunks, SEARCH_DOCUMENT)
    OCI-->>App: vectors
    App->>KB: save chunks + vectors
    Note over User,OCI: Question time
    User->>App: question
    App->>OCI: embed_text(question, SEARCH_QUERY)
    App->>KB: cosine similarity → top-k passages
    App->>OCI: chat(system prompt + numbered passages + history)
    OCI-->>App: grounded answer with [n] citations
    App-->>User: answer + 📎 sources
```

**Project layout**

```
oci-genai-chatbot/
├── app.py                 # Streamlit UI: chat, settings, knowledge-base sidebar, sources
├── oci_client.py          # OCI Generative AI: chat (GENERIC + COHERE) and embed_text, error handling
├── rag.py                 # Document loading, chunking, vector index, retrieval, RAG prompt
├── demo_client.py         # Offline demo backend (no cloud calls)
├── config.py              # Loads and validates settings from .env
├── ingest.py              # CLI to index a folder of documents and test retrieval
├── data/sample_docs/      # Two sample documents to try RAG immediately
├── tests/                 # 23 offline tests (OCI mocked) + Streamlit AppTest UI tests
├── docs/screenshots/
├── .github/workflows/ci.yml
├── .env.example           # Template for your local .env
├── requirements.txt
└── LICENSE                # MIT
```

## ⚡ Quick start (2 minutes, no cloud account needed)

```bash
git clone https://github.com/<your-username>/oci-genai-chatbot.git
cd oci-genai-chatbot
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open <http://localhost:8501>. With no `.env`, the app starts in **🧪 demo mode**.
Click **Load samples**, turn on **Answer from my documents**, and ask:
_"How many days can I work remotely, and what is the home-office allowance?"_

To get real LLM answers, follow the OCI setup below.

## 🔧 OCI setup

### 1. Create an OCI account
Sign up at <https://signup.cloud.oracle.com/>. Choose a **home region that offers Generative AI on demand**. For chat **and** RAG embeddings, the simplest choices are **`us-chicago-1`**, **`eu-frankfurt-1`**, `us-ashburn-1` or `ap-osaka-1`.
Model availability differs by region. See [Pretrained Foundational Models](https://docs.oracle.com/en-us/iaas/Content/generative-ai/pretrained-models.htm) and [Regions with Generative AI](https://docs.oracle.com/en-us/iaas/Content/generative-ai/regions.htm).

> On-demand Generative AI is billed per use and is not part of the Always Free tier. Free-trial credits cover it.

### 2. Create an API key
1. Sign in at <https://cloud.oracle.com/>, then go to profile icon (top right) → **My profile** → **API keys** → **Add API key**.
2. Choose **Generate API key pair**, **download the private key**, and save it as `~/.oci/oci_api_key.pem`.
3. Click **Add**, then copy the **configuration file preview** into `~/.oci/config` (on Windows: `C:\Users\<you>\.oci\config`):

```ini
[DEFAULT]
user=ocid1.user.oc1..<your-user-ocid>
fingerprint=<your-key-fingerprint>
tenancy=ocid1.tenancy.oc1..<your-tenancy-ocid>
region=us-chicago-1
key_file=~/.oci/oci_api_key.pem
```

> 🔒 Keep `~/.oci/` outside the repository. `.gitignore` also blocks `.env`, `*.pem`, `*.key` and the local vector index.

### 3. Get a compartment OCID
Open <https://cloud.oracle.com/identity/compartments> and copy the OCID of your compartment. While testing, you can use the tenancy OCID from <https://cloud.oracle.com/tenancy>.

### 4. Add an IAM policy for Generative AI
Tenancy administrators already have access. For any other user, put the user in a group (for example `genai-users`) and create a policy (**Identity & Security → Policies → Create policy**):

```text
allow group genai-users to use generative-ai-family in compartment <your-compartment-name>
```

See [Generative AI IAM policies](https://docs.oracle.com/en-us/iaas/Content/generative-ai/iam-policies.htm). In an identity domain other than Default, write the group as `'<domain-name>'/'genai-users'`.

### 5. Configure and run

```bash
cp .env.example .env      # Windows: copy .env.example .env
# edit .env: OCI_COMPARTMENT_ID, OCI_REGION, and the model ids if needed

python oci_client.py      # connectivity check: tests chat + embeddings
python ingest.py data/sample_docs --query "home office allowance"   # optional: index from the CLI
streamlit run app.py
```

The sidebar should now show **Mode: ☁️ OCI Generative AI**.

> After you switch from demo mode to OCI, re-index your documents. Each embedding model has its own index, so a fresh OCI index starts out empty.

### Configuration reference (`.env`)

| Variable | Default | Description |
|---|---|---|
| `OCI_COMPARTMENT_ID` | (required for OCI) | Compartment (or tenancy) OCID |
| `OCI_REGION` | `us-chicago-1` | Region with on-demand Generative AI |
| `OCI_GENAI_MODEL_ID` | `meta.llama-3.3-70b-instruct` | On-demand chat model id |
| `OCI_EMBED_MODEL_ID` | `cohere.embed-v4.0` | On-demand embedding model id for RAG |
| `OCI_CONFIG_FILE` | `~/.oci/config` | OCI SDK config file |
| `OCI_CONFIG_PROFILE` | `DEFAULT` | Profile in that file |
| `OCI_GENAI_ENDPOINT` | derived from the region | Override the inference endpoint |
| `APP_MODE` | `auto` | `auto` (OCI if configured, else demo), `oci`, or `demo` |
| `SYSTEM_PROMPT` | short helpful-assistant prompt | Default system prompt |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1000` / `150` | Chunk size and overlap in characters |
| `RAG_TOP_K` | `4` | Default passages per question |
| `VECTOR_STORE_DIR` | `.vectorstore` | Where the local index is saved |

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests cover chunking, PDF and Markdown loading, the vector index (search, persistence, model isolation), OCI request building for chat and embeddings (batches of 96, `SEARCH_DOCUMENT` vs `SEARCH_QUERY`), error mapping, configuration modes, and full Streamlit UI flows through `AppTest`. The OCI client is mocked, so no account is needed. GitHub Actions runs them on every push.

## 🛠️ Troubleshooting

| Symptom | Likely cause |
|---|---|
| Yellow **Demo mode** banner | `.env` missing or incomplete. The banner shows the exact reason. Set `APP_MODE=oci` to get a hard error instead |
| `404 NotAuthorizedOrNotFound` | Wrong compartment OCID, missing IAM policy, or the model is not on demand in this region |
| `401 NotAuthenticated` | Wrong fingerprint, `key_file` path or user OCID in `~/.oci/config` |
| `400 InvalidParameter` | Chat model id used for embeddings (or the reverse), or max tokens above the model's limit |
| "No text found in …pdf" | Scanned PDF with no text layer. Run OCR first |
| `Could not reach …` | Network or proxy problem, or a mistyped region |

## 🗺️ Possible next steps

- Store vectors in **Oracle Database 23ai AI Vector Search** instead of the local index.
- Stream tokens as they are generated (`is_stream=True`).
- Rerank retrieved passages before sending them to the model.

## 📸 Screenshots

**Answer grounded in the sample documents, with cited sources** (demo mode)

![Chat with RAG sources](docs/screenshots/chat.png)

**Settings and knowledge-base sidebar**

![Sidebar](docs/screenshots/sidebar.png)

## 📄 License

[MIT](LICENSE)

---

**Author:** Mohamed Ali Farhat – 2026-12-05
