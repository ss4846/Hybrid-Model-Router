from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseSettings):
    #tells pydantic-settings to read values from .env automatically
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = str(os.getenv("OPENAI_API_KEY"))
    cloud_model: str = "gpt-6.2-sol"
    local_model: str = "qwen3:1.7b"
    ollama_base_url: str = "http://localhost:11434"

settings = Settings()