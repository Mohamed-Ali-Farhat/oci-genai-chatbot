# 💬 oci-genai-chatbot

A small, clean **Python chatbot** that answers your questions with **Oracle Cloud Infrastructure (OCI) Generative AI**.
It has a **Streamlit** web UI with chat history, an editable system prompt, and sliders for temperature and max tokens.
It calls the official **OCI Python SDK** (`GenerativeAiInferenceClient.chat`) against an **on-demand** chat model.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Oracle Cloud](https://img.shields.io/badge/Oracle%20Cloud-Generative%20AI-C74634?logo=oracle&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## ✨ What it does

- Multi-turn chat: the whole conversation is sent on each turn, so the model keeps context.
- **System prompt** you can edit live from the sidebar.
- **Temperature** and **max tokens** sliders.
- Works with both OCI chat API formats:
  - `GENERIC` for Meta Llama, OpenAI gpt-oss, Google Gemini and xAI Grok models
  - `COHERE` for Cohere Command models (chosen automatically when the model id starts with `cohere.`)
- Clear error messages for common problems: missing config, wrong OCID, missing IAM policy, model not available in your region, and rate limits.
- Token usage shown under each answer.
- Configured entirely through `.env`. No secrets live in the code.

## ☁️ Oracle services used

| Service | Purpose |
|---|---|
| **OCI Generative AI** (inference, on-demand serving) | Hosts the chat LLM, called via the `chat` operation |
| **OCI Identity and Access Management (IAM)** | API-key authentication and the policy that allows Generative AI use |
| **OCI Compartments** | Logical container that the request is billed and authorized against |
| **OCI Python SDK** (`oci`) | `GenerativeAiInferenceClient`, request signing, retries |

## 🏗️ Architecture

```mermaid
flowchart LR
    U([👤 User]) -->|types a question| UI[Streamlit UI<br/>app.py]
    UI -->|history, system prompt,<br/>temperature, max tokens| C[OCIChatClient<br/>oci_client.py]
    CFG[config.py<br/>.env + ~/.oci/config] --> C
    C -->|signed HTTPS request<br/>ChatDetails + OnDemandServingMode| EP{{OCI Generative AI<br/>Inference endpoint<br/>inference.generativeai.&lt;region&gt;.oci.oraclecloud.com}}
    IAM[(OCI IAM<br/>API key + policy)] -. authorizes .-> EP
    EP --> M[On-demand chat model<br/>e.g. meta.llama-3.3-70b-instruct]
    M -->|answer + token usage| C
    C -->|ChatReply| UI
```

**Project layout**

```
oci-genai-chatbot/
├── app.py               # Streamlit UI (chat history, sidebar controls)
├── oci_client.py        # OCI Generative AI wrapper (GENERIC + COHERE formats, error handling)
├── config.py            # Loads and validates settings from .env
├── tests/               # Offline unit tests (the OCI client is mocked)
├── .env.example         # Template for your local .env
├── requirements.txt
└── LICENSE              # MIT
```

## 🔧 OCI setup

### 1. Create a free OCI account
Sign up at <https://www.oracle.com/cloud/free/>. Choose a **home region that offers Generative AI on demand**, for example `us-chicago-1`, `eu-frankfurt-1`, `uk-london-1`, `sa-saopaulo-1`, `ap-osaka-1`, `ap-hyderabad-1`, `us-ashburn-1` or `us-phoenix-1`.
Model availability differs by region. Check [Pretrained Foundational Models](https://docs.oracle.com/en-us/iaas/Content/generative-ai/pretrained-models.htm) and [Regions with Generative AI](https://docs.oracle.com/en-us/iaas/Content/generative-ai/regions.htm).

> On-demand Generative AI is billed per use and is not part of the Always Free tier. Free-trial credits cover it.

### 2. Create an API key
1. OCI Console → profile icon (top right) → **My profile** → **API keys** → **Add API key**.
2. **Generate API key pair**, then **download the private key**. Save it as `~/.oci/oci_api_key.pem`.
3. Click **Add**, then copy the **configuration file preview** into `~/.oci/config`:

```ini
[DEFAULT]
user=ocid1.user.oc1..<your-user-ocid>
fingerprint=<your-key-fingerprint>
tenancy=ocid1.tenancy.oc1..<your-tenancy-ocid>
region=us-chicago-1
key_file=~/.oci/oci_api_key.pem
```

> 🔒 Keep `~/.oci/` outside the repository. `.gitignore` also blocks `*.pem`, `*.key` and `.env`.

### 3. Get a compartment OCID
Console → **Identity & Security → Compartments**. Copy the OCID of the compartment you want to use. You can also use the tenancy (root) OCID while testing.

### 4. Add an IAM policy for Generative AI
Tenancy administrators already have access. For any other user, put the user in a group (for example `genai-users`) and create a policy (**Identity & Security → Policies → Create policy**):

```text
allow group genai-users to use generative-ai-family in compartment <your-compartment-name>
```

For least privilege on chat only, you can grant the `generative-ai-chat` resource type instead. See [Generative AI IAM policies](https://docs.oracle.com/en-us/iaas/Content/generative-ai/iam-policies.htm).
In an identity domain other than Default, write the group as `'<domain-name>'/'genai-users'`.

## 🚀 How to run

```bash
git clone https://github.com/<your-username>/oci-genai-chatbot.git
cd oci-genai-chatbot

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # Windows: copy .env.example .env
# edit .env: OCI_COMPARTMENT_ID, OCI_REGION, OCI_GENAI_MODEL_ID, OCI_CONFIG_PROFILE
```

Check the connection from the terminal:

```bash
python oci_client.py
```

Start the web app:

```bash
streamlit run app.py
```

Then open <http://localhost:8501>.

### Configuration reference (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `OCI_COMPARTMENT_ID` | ✅ | | Compartment (or tenancy) OCID |
| `OCI_REGION` | | `us-chicago-1` | Region with on-demand Generative AI |
| `OCI_GENAI_MODEL_ID` | | `meta.llama-3.3-70b-instruct` | On-demand chat model id |
| `OCI_CONFIG_FILE` | | `~/.oci/config` | OCI SDK config file |
| `OCI_CONFIG_PROFILE` | | `DEFAULT` | Profile in that file |
| `OCI_GENAI_ENDPOINT` | | derived from the region | Override the inference endpoint |
| `SYSTEM_PROMPT` | | short helpful-assistant prompt | Default system prompt |

### Run the tests

The tests mock the OCI client, so they need no cloud account:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## 🛠️ Troubleshooting

| Error | Likely cause |
|---|---|
| `404 NotAuthorizedOrNotFound` | Wrong compartment OCID, missing IAM policy, or the model is not on demand in this region |
| `401 NotAuthenticated` | Wrong fingerprint, `key_file` path or user OCID in `~/.oci/config` |
| `400 InvalidParameter` | The model is not a chat model, or max tokens is above the model's limit |
| `Could not reach …` | Network or proxy problem, or a mistyped region |

## 📸 Screenshots

_Add your screenshots to `docs/screenshots/` and they will show here._

| Chat | Settings sidebar |
|---|---|
| ![Chat](docs/screenshots/chat.png) | ![Sidebar](docs/screenshots/sidebar.png) |

## 📄 License

[MIT](LICENSE)

---

**Author:** Mohamed Ali Farhat – 2026-12-05
