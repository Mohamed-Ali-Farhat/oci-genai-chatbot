"""Application settings loaded from environment variables / a local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent

# Load .env from the project folder (never committed; see .env.example).
load_dotenv(PROJECT_DIR / ".env")

DEFAULT_REGION = "us-chicago-1"
DEFAULT_MODEL_ID = "meta.llama-3.3-70b-instruct"
DEFAULT_EMBED_MODEL_ID = "cohere.embed-v4.0"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant. Answer clearly and say when you are not sure."
)


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    compartment_id: str
    region: str
    model_id: str
    embed_model_id: str
    oci_config_file: str
    oci_profile: str
    endpoint: str
    system_prompt: str
    vector_store_dir: Path
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    demo: bool = False
    demo_reason: str = ""

    @property
    def api_format(self) -> str:
        """Cohere models use the COHERE chat format; every other family uses GENERIC."""
        return "COHERE" if self.model_id.lower().startswith("cohere.") else "GENERIC"


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw else default
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got '{raw}'.") from exc


def _validate_oci(compartment_id: str, config_file: str) -> None:
    if not compartment_id:
        raise ConfigError(
            "OCI_COMPARTMENT_ID is not set. Copy .env.example to .env and fill it in."
        )
    if not compartment_id.startswith(("ocid1.compartment.", "ocid1.tenancy.")):
        raise ConfigError(
            "OCI_COMPARTMENT_ID must be a compartment (or tenancy) OCID, "
            "starting with 'ocid1.compartment.' or 'ocid1.tenancy.'."
        )
    if not Path(config_file).is_file():
        raise ConfigError(
            f"OCI config file not found at '{config_file}'. "
            "Create an API key in the OCI Console and save the config snippet there."
        )


def load_settings() -> Settings:
    """Read settings from the environment.

    APP_MODE controls the backend:
      * ``oci``  - always use OCI Generative AI; raise ConfigError if it is not configured.
      * ``demo`` - always use the offline demo backend (no cloud calls).
      * ``auto`` - (default) use OCI when configured, otherwise fall back to demo mode.
    """
    mode = _env("APP_MODE", "auto").lower()
    if mode not in {"auto", "oci", "demo"}:
        raise ConfigError("APP_MODE must be one of: auto, oci, demo.")

    compartment_id = _env("OCI_COMPARTMENT_ID")
    region = _env("OCI_REGION", DEFAULT_REGION)
    config_file = os.path.expanduser(_env("OCI_CONFIG_FILE", "~/.oci/config"))

    demo, demo_reason = mode == "demo", "APP_MODE=demo"
    if mode != "demo":
        try:
            _validate_oci(compartment_id, config_file)
        except ConfigError as exc:
            if mode == "oci":
                raise
            demo, demo_reason = True, str(exc)

    chunk_size = _env_int("RAG_CHUNK_SIZE", 1000)
    chunk_overlap = _env_int("RAG_CHUNK_OVERLAP", 150)
    if not 0 <= chunk_overlap < chunk_size:
        raise ConfigError("RAG_CHUNK_OVERLAP must be >= 0 and smaller than RAG_CHUNK_SIZE.")

    store_dir = Path(os.path.expanduser(_env("VECTOR_STORE_DIR", ".vectorstore")))
    if not store_dir.is_absolute():
        store_dir = PROJECT_DIR / store_dir

    return Settings(
        compartment_id=compartment_id,
        region=region,
        model_id=_env("OCI_GENAI_MODEL_ID", DEFAULT_MODEL_ID),
        embed_model_id=_env("OCI_EMBED_MODEL_ID", DEFAULT_EMBED_MODEL_ID),
        oci_config_file=config_file,
        oci_profile=_env("OCI_CONFIG_PROFILE", "DEFAULT"),
        endpoint=_env(
            "OCI_GENAI_ENDPOINT",
            f"https://inference.generativeai.{region}.oci.oraclecloud.com",
        ),
        system_prompt=_env("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        vector_store_dir=store_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=_env_int("RAG_TOP_K", 4),
        demo=demo,
        demo_reason=demo_reason if demo else "",
    )
