from fastapi import FastAPI, HTTPException

from app.chat.service import has_image_input, run_chat
from app.graph.rag_workflow import RagWorkflowRunner
from app.graph.workflow import GraphWorkflowRunner
from app.llm.factory import available_models, get_model_spec
from app.schemas import (
    ChatModelInfo,
    ChatRequest,
    ChatResponse,
    GraphChatRequest,
    GraphChatResponse,
    RagChatRequest,
    RagChatResponse,
)

app = FastAPI(title="Multi-Cloud LangChain FastAPI")
graph_runner = GraphWorkflowRunner()
rag_runner = RagWorkflowRunner()


@app.get("/")
def read_root() -> dict[str, str]:
    return {"message": "Chat API scaffold is ready."}


@app.get("/chat/models", response_model=list[ChatModelInfo])
def list_chat_models() -> list[ChatModelInfo]:
    return [
        ChatModelInfo(
            model_id=model.model_id,
            provider=model.provider,
            family=model.family,
            model_name=model.model_name,
            supports_multimodal_input=model.supports_multimodal_input,
        )
        for model in available_models()
    ]


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        spec = get_model_spec(request.model_id)

        if has_image_input(request.messages) and not spec.supports_multimodal_input:
            raise ValueError(f"model_id={request.model_id} does not support multimodal image input.")

        output = run_chat(
            messages=request.messages,
            spec=spec,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model invocation failed: {exc}") from exc

    return ChatResponse(
        model_id=spec.model_id,
        provider=spec.provider,
        family=spec.family,
        output=output,
    )


@app.post("/graph/chat", response_model=GraphChatResponse)
def graph_chat(request: GraphChatRequest) -> GraphChatResponse:
    try:
        spec = get_model_spec(request.model_id)

        if has_image_input(request.messages) and not spec.supports_multimodal_input:
            raise ValueError(f"model_id={request.model_id} does not support multimodal image input.")

        return graph_runner.run(
            messages=request.messages,
            spec=spec,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LangGraph invocation failed: {exc}") from exc


@app.post("/graph/rag/chat", response_model=RagChatResponse)
def graph_rag_chat(request: RagChatRequest) -> RagChatResponse:
    try:
        spec = get_model_spec(request.model_id)

        if has_image_input(request.messages) and not spec.supports_multimodal_input:
            raise ValueError(f"model_id={request.model_id} does not support multimodal image input.")

        return rag_runner.run(
            messages=request.messages,
            spec=spec,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LangGraph RAG invocation failed: {exc}") from exc
