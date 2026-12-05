from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str
    database_url: str = "postgresql://postgres:postgres@localhost:5432/ragdb"
    chroma_dir: str = "chroma_db"

    llm_model: str = "gemini-2.5-flash"
    embedding_model: str = "models/gemini-embedding-001"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    history_window: int = 6  # last N messages used for follow-up rewriting

    # HITL triggers
    low_confidence_threshold: float = 0.45
    sensitive_keywords: str = (
        "medical,diagnosis,dosage,legal,lawsuit,contract,tax,investment,salary,confidential,password"
    )

    @property
    def sqlalchemy_url(self) -> str:
        return self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)

    @property
    def sensitive_list(self) -> list[str]:
        return [k.strip().lower() for k in self.sensitive_keywords.split(",") if k.strip()]


settings = Settings()
