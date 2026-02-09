from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.llm.factory import ChatModelSpec, build_chat_model
from app.retrieval.simple_store import RetrievedDoc, SimpleInMemoryRetriever
from app.schemas import ChatMessage, RagChatResponse


class RagWorkflowState(TypedDict):
    messages: list[ChatMessage]
    query: str
    retrieved_docs: list[RetrievedDoc]
    output: str


class RagWorkflowRunner:
    def __init__(self, retriever: SimpleInMemoryRetriever | None = None) -> None:
        self.retriever = retriever or SimpleInMemoryRetriever()

    def _extract_query(self, state: RagWorkflowState) -> RagWorkflowState:
        for message in reversed(state["messages"]):
            if message.role != "user":
                continue
            text_parts = [part.text for part in message.content if getattr(part, "type", "") == "text"]
            if text_parts:
                state["query"] = " ".join(text_parts)
                return state
        state["query"] = ""
        return state

    def _retrieve(self, state: RagWorkflowState) -> RagWorkflowState:
        state["retrieved_docs"] = self.retriever.search(query=state["query"], top_k=3)
        return state

    def _generate(self, state: RagWorkflowState, spec: ChatModelSpec, temperature: float, max_tokens: int | None) -> RagWorkflowState:
        model = build_chat_model(spec.model_id, temperature, max_tokens)
        docs = state["retrieved_docs"]

        if docs:
            context = "\n\n".join([f"[{doc.id}] {doc.content}" for doc in docs])
            prompt = (
                "You are a helpful assistant. Answer only with grounded context when available.\n"
                "If context is insufficient, explicitly say you do not have enough information.\n"
                "Cite sources using doc ids like [shipping-policy].\n"
                f"Context:\n{context}\n\n"
                f"Question:\n{state['query']}"
            )
        else:
            prompt = (
                "No retrieval context found. Be transparent if information is insufficient.\n"
                f"Question:\n{state['query']}"
            )

        output = model.invoke([SystemMessage(content="RAG answering mode"), HumanMessage(content=prompt)])
        state["output"] = output.content if isinstance(output.content, str) else str(output.content)
        return state

    def run(
        self,
        messages: list[ChatMessage],
        spec: ChatModelSpec,
        temperature: float,
        max_tokens: int | None,
    ) -> RagChatResponse:
        graph = StateGraph(RagWorkflowState)
        graph.add_node("extract_query", self._extract_query)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node(
            "generate",
            lambda state: self._generate(
                state,
                spec=spec,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
        )
        graph.add_edge(START, "extract_query")
        graph.add_edge("extract_query", "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)

        app = graph.compile()
        result = app.invoke(
            {
                "messages": messages,
                "query": "",
                "retrieved_docs": [],
                "output": "",
            }
        )

        return RagChatResponse(
            model_id=spec.model_id,
            provider=spec.provider,
            family=spec.family,
            query=result["query"],
            retrieved_doc_ids=[doc.id for doc in result["retrieved_docs"]],
            output=result["output"],
        )
