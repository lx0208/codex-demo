# FastAPI + LangChain Multi-Cloud Chat API

This project provides a front-end oriented chat API with model switching across Cohere/Gemini/ChatGPT families.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configure `.env`

```dotenv
DEFAULT_MODEL_ID=chatgpt-4o-mini

# Azure OpenAI
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-01
AZURE_OPENAI_DEPLOYMENT_CHATGPT_4O_MINI=<deployment-name>
AZURE_OPENAI_DEPLOYMENT_CHATGPT_4O=<deployment-name>

# GCP Gemini (Vertex AI)
GCP_PROJECT_ID=<gcp-project-id>
GCP_LOCATION=us-central1
GCP_GEMINI_MODEL_FLASH=gemini-1.5-flash
GCP_GEMINI_MODEL_PRO=gemini-1.5-pro
# Also set GOOGLE_APPLICATION_CREDENTIALS in your shell.

# OCI Cohere (OCI Generative AI)
OCI_GENAI_SERVICE_ENDPOINT=https://inference.generativeai.<region>.oci.oraclecloud.com
OCI_COMPARTMENT_ID=<ocid1.compartment...>
OCI_AUTH_TYPE=API_KEY
OCI_COHERE_MODEL_COMMAND_R=<cohere-model-id>
OCI_COHERE_MODEL_COMMAND_R_PLUS=<cohere-model-id>
```

## Run

```powershell
uvicorn main:app --reload
```

## API

- `GET /chat/models`: list selectable models for web UI.
- `POST /chat`: unified chat endpoint.
- `POST /graph/chat`: LangGraph workflow endpoint (intent routing + optional DB retrieval + answer generation).
- `POST /graph/rag/chat`: simple RAG workflow endpoint (query extraction + retrieval + grounded answer).

Example request:

```json
{
  "model_id": "chatgpt-4o-mini",
  "messages": [
    {
      "role": "user",
      "content": [{"type": "text", "text": "Hello"}]
    }
  ],
  "temperature": 0.2,
  "max_tokens": 256
}
```

Current output is text-only. Session history persistence is intentionally left for next step.
