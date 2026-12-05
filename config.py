"""Application settings loaded from environment variables / a local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project folder (never committed; see .env.example).
load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_REGION = "us-chicago-1"
DEFAULT_MODEL_ID = "meta.llama-3.3-70b-instruct"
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
    oci_config_file: str
    oci_profile: str
    endpoint: str
    system_prompt: str

    @property
    def api_format(self) -> str:
        """Cohere models use the COHERE chat format; every other family uses GENERIC."""
        return "COHERE" if self.model_id.lower().startswith("cohere.") else "GENERIC"


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def load_settings() -> Settings:
    """Read settings from the environment and validate them."""
    compartment_id = _env("OCI_COMPARTMENT_ID")
    region = _env("OCI_REGION", DEFAULT_REGION)
    model_id = _env("OCI_GENAI_MODEL_ID", DEFAULT_MODEL_ID)
    config_file = os.path.expanduser(_env("OCI_CONFIG_FILE", "~/.oci/config"))
    profile = _env("OCI_CONFIG_PROFILE", "DEFAULT")
    endpoint = _env(
        "OCI_GENAI_ENDPOINT",
        f"https://inference.generativeai.{region}.oci.oraclecloud.com",
    )
    system_prompt = _env("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)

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

    return Settings(
        compartment_id=compartment_id,
        region=region,
        model_id=model_id,
        oci_config_file=config_file,
        oci_profile=profile,
        endpoint=endpoint,
        system_prompt=system_prompt,
    )
