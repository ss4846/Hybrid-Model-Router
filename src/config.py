from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    #tells pydantic-settings to read values from .env automatically
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str
    cloud_model: str = "gpt-6.2-sol"
    local_model: str = "qwen3:1.7b"
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    redis_url: str = "redis://localhost:6379"

settings = Settings()