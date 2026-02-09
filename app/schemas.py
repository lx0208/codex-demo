from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.llm.factory import ModelFamily, Provider


class TextContentPart(BaseModel):
    type: Literal["text"] = "text"
    text: str = Field(min_length=1)


class ImageURLContentPart(BaseModel):
    type: Literal["image_url"] = "image_url"
    image_url: str = Field(min_length=1)


ContentPart = Annotated[TextContentPart | ImageURLContentPart, Field(discriminator="type")]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: list[ContentPart] = Field(min_length=1)


class ChatRequest(BaseModel):
    model_id: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)


class ChatResponse(BaseModel):
    model_id: str
    provider: Provider
    family: ModelFamily
    output: str


class ChatModelInfo(BaseModel):
    model_id: str
    provider: Provider
    family: ModelFamily
    model_name: str
    supports_multimodal_input: bool


class GraphChatRequest(BaseModel):
    model_id: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)


class GraphChatResponse(BaseModel):
    model_id: str
    provider: Provider
    family: ModelFamily
    need_retrieval: bool
    retrieval_reason: str
    retrieved_doc_ids: list[str]
    output: str


class RagChatRequest(BaseModel):
    model_id: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)


class RagChatResponse(BaseModel):
    model_id: str
    provider: Provider
    family: ModelFamily
    query: str
    retrieved_doc_ids: list[str]
    output: str
