from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    database_url: str = "postgresql://postgres:postgres@localhost:5432/revops_agent"
    openai_api_key: str
    slack_webhook_url: str = ""  # Optional: falls back to console log if empty

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()