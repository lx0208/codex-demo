from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

from app.llm.factory import ChatModelSpec, ModelFamily, build_chat_model
from app.schemas import ChatMessage, ImageURLContentPart, TextContentPart


class MultiModalContentSerializer:
    def __init__(self, family: ModelFamily) -> None:
        self.family = family

    def _serialize_part(self, part: TextContentPart | ImageURLContentPart) -> dict[str, object]:
        if isinstance(part, TextContentPart):
            return {"type": "text", "text": part.text}

        if self.family == ModelFamily.CHATGPT:
            return {"type": "image_url", "image_url": {"url": part.image_url}}
        return {"type": "image_url", "image_url": part.image_url}

    def serialize_message_content(self, message: ChatMessage) -> str | list[dict[str, object]]:
        if len(message.content) == 1 and isinstance(message.content[0], TextContentPart):
            return message.content[0].text
        return [self._serialize_part(part) for part in message.content]


class LangChainMessageMapper:
    def __init__(self, family: ModelFamily) -> None:
        self.serializer = MultiModalContentSerializer(family=family)

    def to_langchain_message(self, message: ChatMessage) -> BaseMessage:
        content = self.serializer.serialize_message_content(message)
        if message.role == "system":
            return SystemMessage(content=content)
        if message.role == "assistant":
            return AIMessage(content=content)
        return HumanMessage(content=content)


def has_image_input(messages: list[ChatMessage]) -> bool:
    for message in messages:
        if any(part.type == "image_url" for part in message.content):
            return True
    return False


def run_chat(messages: list[ChatMessage], spec: ChatModelSpec, temperature: float, max_tokens: int | None) -> str:
    model = build_chat_model(spec.model_id, temperature, max_tokens)
    mapper = LangChainMessageMapper(family=spec.family)
    lc_messages = [mapper.to_langchain_message(message) for message in messages]

    chain = model | StrOutputParser()
    return chain.invoke(lc_messages)
