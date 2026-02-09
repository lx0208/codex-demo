from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph

from app.chat.service import LangChainMessageMapper
from app.llm.factory import ChatModelSpec, build_chat_model
from app.retrieval.simple_store import RetrievedDoc, SimpleInMemoryRetriever
from app.schemas import ChatMessage, GraphChatResponse


class WorkflowState(TypedDict):
    messages: list[ChatMessage]
    need_retrieval: bool
    retrieval_reason: str
    retrieved_docs: list[RetrievedDoc]
    output: str


class GraphWorkflowRunner:
    def __init__(self, retriever: SimpleInMemoryRetriever | None = None) -> None:
        self.retriever = retriever or SimpleInMemoryRetriever()

    def _latest_user_text(self, messages: list[ChatMessage]) -> str:
        for message in reversed(messages):
            if message.role != "user":
                continue
            text_parts = [part.text for part in message.content if getattr(part, "type", "") == "text"]
            if text_parts:
                return " ".join(text_parts)
        return ""

    def _detect_intent(self, state: WorkflowState, spec: ChatModelSpec, temperature: float, max_tokens: int | None) -> WorkflowState:
        model = build_chat_model(spec.model_id, temperature, max_tokens)
        query = self._latest_user_text(state["messages"])

        prompt = (
            "You are a router. Decide if external DB retrieval is needed.\n"
            "Return strictly one line in format: NEED_RETRIEVAL=<yes|no>;REASON=<short reason>\n"
            "Use yes when user asks policy/fact/knowledge not obvious from conversation.\n"
            f"User query: {query}"
        )
        result = model.invoke(prompt)
        text = result.content if isinstance(result.content, str) else str(result.content)
        normalized = text.strip().lower()

        need_retrieval = "need_retrieval=yes" in normalized
        reason = "llm_routing"
        if "reason=" in normalized:
            reason = normalized.split("reason=", maxsplit=1)[1].strip() or reason

        state["need_retrieval"] = need_retrieval
        state["retrieval_reason"] = reason
        return state

    def _route_after_intent(self, state: WorkflowState) -> str:
        return "retrieve" if state["need_retrieval"] else "respond"

    def _retrieve(self, state: WorkflowState) -> WorkflowState:
        query = self._latest_user_text(state["messages"])
        state["retrieved_docs"] = self.retriever.search(query=query, top_k=3)
        return state

    def _respond(self, state: WorkflowState, spec: ChatModelSpec, temperature: float, max_tokens: int | None) -> WorkflowState:
        model = build_chat_model(spec.model_id, temperature, max_tokens)
        mapper = LangChainMessageMapper(family=spec.family)
        lc_messages = [mapper.to_langchain_message(message) for message in state["messages"]]

        docs = state["retrieved_docs"]
        if docs:
            context = "\n\n".join([f"[{doc.id}] {doc.content}" for doc in docs])
            system_hint = (
                "You have external retrieval context. Prefer grounded answers and cite doc ids like [shipping-policy].\n"
                f"Context:\n{context}"
            )
            output = model.invoke([SystemMessage(content=system_hint), *lc_messages])
        else:
            output = model.invoke(lc_messages)

        state["output"] = output.content if isinstance(output.content, str) else str(output.content)
        return state

    def run(
        self,
        messages: list[ChatMessage],
        spec: ChatModelSpec,
        temperature: float,
        max_tokens: int | None,
    ) -> GraphChatResponse:
        graph = StateGraph(WorkflowState)

        graph.add_node(
            "intent",
            lambda state: self._detect_intent(
                state,
                spec=spec,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
        )
        graph.add_node("retrieve", self._retrieve)
        graph.add_node(
            "respond",
            lambda state: self._respond(
                state,
                spec=spec,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
        )

        graph.add_edge(START, "intent")
        graph.add_conditional_edges("intent", self._route_after_intent, {"retrieve": "retrieve", "respond": "respond"})
        graph.add_edge("retrieve", "respond")
        graph.add_edge("respond", END)

        app = graph.compile()

        result = app.invoke(
            {
                "messages": messages,
                "need_retrieval": False,
                "retrieval_reason": "",
                "retrieved_docs": [],
                "output": "",
            }
        )

        return GraphChatResponse(
            model_id=spec.model_id,
            provider=spec.provider,
            family=spec.family,
            need_retrieval=result["need_retrieval"],
            retrieval_reason=result["retrieval_reason"],
            retrieved_doc_ids=[doc.id for doc in result["retrieved_docs"]],
            output=result["output"],
        )
