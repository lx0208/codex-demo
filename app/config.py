from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    default_model_id: str = "chatgpt-4o-mini"

    azure_openai_api_key: str | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str = "2024-02-01"
    azure_openai_deployment_chatgpt_4o_mini: str | None = None
    azure_openai_deployment_chatgpt_4o: str | None = None

    gcp_project_id: str | None = None
    gcp_location: str = "us-central1"
    gcp_gemini_model_flash: str = "gemini-1.5-flash"
    gcp_gemini_model_pro: str = "gemini-1.5-pro"

    oci_genai_service_endpoint: str | None = None
    oci_compartment_id: str | None = None
    oci_auth_type: str = "API_KEY"
    oci_cohere_model_command_r: str | None = None
    oci_cohere_model_command_r_plus: str | None = None


settings = Settings()
