from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field

from app.config import settings


class Provider(str, Enum):
    AZURE_OPENAI = "azure_openai"
    GCP_VERTEX = "gcp_vertex"
    OCI_GENAI = "oci_genai"


class ModelFamily(str, Enum):
    CHATGPT = "chatgpt"
    GEMINI = "gemini"
    COHERE = "cohere"


class ChatModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str
    provider: Provider
    family: ModelFamily
    model_name: str
    supports_multimodal_input: bool


class ChatModelBuildRequest(BaseModel):
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)


class ChatModelProvider(ABC):
    provider: Provider

    @abstractmethod
    def build(self, spec: ChatModelSpec, request: ChatModelBuildRequest) -> BaseChatModel:
        raise NotImplementedError


class AzureOpenAIProvider(ChatModelProvider):
    provider = Provider.AZURE_OPENAI

    def build(self, spec: ChatModelSpec, request: ChatModelBuildRequest) -> BaseChatModel:
        if not settings.azure_openai_api_key or not settings.azure_openai_endpoint:
            raise ValueError("Azure OpenAI is not configured. Set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT.")
        if spec.model_name == "unset":
            raise ValueError(f"Azure deployment is not configured for model_id={spec.model_id}.")

        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            api_key=settings.azure_openai_api_key,
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
            azure_deployment=spec.model_name,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )


class VertexGeminiProvider(ChatModelProvider):
    provider = Provider.GCP_VERTEX

    def build(self, spec: ChatModelSpec, request: ChatModelBuildRequest) -> BaseChatModel:
        if not settings.gcp_project_id:
            raise ValueError("GCP Gemini is not configured. Set GCP_PROJECT_ID and credentials.")

        from langchain_google_vertexai import ChatVertexAI

        return ChatVertexAI(
            model_name=spec.model_name,
            project=settings.gcp_project_id,
            location=settings.gcp_location,
            temperature=request.temperature,
            max_output_tokens=request.max_tokens,
        )


class OciCohereProvider(ChatModelProvider):
    provider = Provider.OCI_GENAI

    def build(self, spec: ChatModelSpec, request: ChatModelBuildRequest) -> BaseChatModel:
        if not settings.oci_genai_service_endpoint or not settings.oci_compartment_id:
            raise ValueError(
                "OCI GenAI is not configured. Set OCI_GENAI_SERVICE_ENDPOINT and OCI_COMPARTMENT_ID."
            )
        if spec.model_name == "unset":
            raise ValueError(f"OCI Cohere model id is not configured for model_id={spec.model_id}.")

        from langchain_community.chat_models import ChatOCIGenAI

        model_kwargs: dict[str, float | int] = {"temperature": request.temperature}
        if request.max_tokens is not None:
            model_kwargs["max_tokens"] = request.max_tokens

        return ChatOCIGenAI(
            model_id=spec.model_name,
            service_endpoint=settings.oci_genai_service_endpoint,
            compartment_id=settings.oci_compartment_id,
            auth_type=settings.oci_auth_type,
            model_kwargs=model_kwargs,
        )


class ModelCatalog:
    def __init__(self, specs: dict[str, ChatModelSpec], providers: dict[Provider, ChatModelProvider]) -> None:
        self._specs = specs
        self._providers = providers

    @classmethod
    def from_settings(cls) -> "ModelCatalog":
        specs = {
            "chatgpt-4o-mini": ChatModelSpec(
                model_id="chatgpt-4o-mini",
                provider=Provider.AZURE_OPENAI,
                family=ModelFamily.CHATGPT,
                model_name=settings.azure_openai_deployment_chatgpt_4o_mini or "unset",
                supports_multimodal_input=True,
            ),
            "chatgpt-4o": ChatModelSpec(
                model_id="chatgpt-4o",
                provider=Provider.AZURE_OPENAI,
                family=ModelFamily.CHATGPT,
                model_name=settings.azure_openai_deployment_chatgpt_4o or "unset",
                supports_multimodal_input=True,
            ),
            "gemini-1.5-flash": ChatModelSpec(
                model_id="gemini-1.5-flash",
                provider=Provider.GCP_VERTEX,
                family=ModelFamily.GEMINI,
                model_name=settings.gcp_gemini_model_flash,
                supports_multimodal_input=True,
            ),
            "gemini-1.5-pro": ChatModelSpec(
                model_id="gemini-1.5-pro",
                provider=Provider.GCP_VERTEX,
                family=ModelFamily.GEMINI,
                model_name=settings.gcp_gemini_model_pro,
                supports_multimodal_input=True,
            ),
            "cohere-command-r": ChatModelSpec(
                model_id="cohere-command-r",
                provider=Provider.OCI_GENAI,
                family=ModelFamily.COHERE,
                model_name=settings.oci_cohere_model_command_r or "unset",
                supports_multimodal_input=False,
            ),
            "cohere-command-r-plus": ChatModelSpec(
                model_id="cohere-command-r-plus",
                provider=Provider.OCI_GENAI,
                family=ModelFamily.COHERE,
                model_name=settings.oci_cohere_model_command_r_plus or "unset",
                supports_multimodal_input=False,
            ),
        }

        providers: dict[Provider, ChatModelProvider] = {
            Provider.AZURE_OPENAI: AzureOpenAIProvider(),
            Provider.GCP_VERTEX: VertexGeminiProvider(),
            Provider.OCI_GENAI: OciCohereProvider(),
        }
        return cls(specs=specs, providers=providers)

    def available_models(self) -> list[ChatModelSpec]:
        return list(self._specs.values())

    def get_model_spec(self, model_id: str) -> ChatModelSpec:
        spec = self._specs.get(model_id)
        if spec is None:
            raise ValueError(f"Unsupported model_id: {model_id}")
        return spec

    def build_chat_model(self, model_id: str, request: ChatModelBuildRequest) -> BaseChatModel:
        spec = self.get_model_spec(model_id)
        provider = self._providers.get(spec.provider)
        if provider is None:
            raise ValueError(f"Unsupported provider: {spec.provider}")
        return provider.build(spec=spec, request=request)


model_catalog = ModelCatalog.from_settings()


def available_models() -> list[ChatModelSpec]:
    return model_catalog.available_models()


def get_model_spec(model_id: str) -> ChatModelSpec:
    return model_catalog.get_model_spec(model_id)


def build_chat_model(model_id: str, temperature: float, max_tokens: int | None) -> BaseChatModel:
    request = ChatModelBuildRequest(temperature=temperature, max_tokens=max_tokens)
    return model_catalog.build_chat_model(model_id=model_id, request=request)
