"""
Shared helpers for the Voyage (VoyageAI by MongoDB) provider.
"""

from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._version import version
from litellm.secret_managers.main import get_secret_str

VOYAGE_API_BASE: Final = "https://api.voyageai.com/v1"
MONGODB_API_BASE: Final = "https://ai.mongodb.com/v1"
MONGODB_API_KEY_PREFIX: Final = "al-"
VOYAGE_WRAPPER: Final = f"litellm/{version}"


def get_voyage_api_key(api_key: str | None = None) -> str | None:
    """Resolve the key a Voyage request will authenticate with, explicit value first."""
    return (
        api_key
        or get_secret_str("VOYAGE_API_KEY")
        or get_secret_str("VOYAGE_AI_API_KEY")
        or get_secret_str("VOYAGE_AI_TOKEN")
    )


def get_default_base_url(api_key: str | None = None) -> str:
    """
    Pick the host that issued the key: MongoDB-issued keys (``al-`` prefix) are only
    valid on ai.mongodb.com, every other key on api.voyageai.com.

    Mirrors ``voyageai.util.get_default_base_url`` in the official SDK:
    https://github.com/voyage-ai/voyageai-python/blob/main/voyageai/util.py
    """
    resolved: Final = get_voyage_api_key(api_key)
    if resolved is not None and resolved.startswith(MONGODB_API_KEY_PREFIX):
        return MONGODB_API_BASE
    return VOYAGE_API_BASE


def get_voyage_api_base(api_base: str | None = None, api_key: str | None = None) -> str:
    return api_base or get_secret_str("VOYAGE_API_BASE") or get_default_base_url(api_key)


def get_voyage_headers(api_key: str | None, model: str) -> tuple[tuple[str, str], ...]:
    return (
        ("Authorization", f"Bearer {get_voyage_api_key(api_key)}"),
        ("X-Voyage-Model", model),
        ("X-Voyage-Wrapper", VOYAGE_WRAPPER),
    )


class _VoyageErrorBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    detail: str


def extract_error_detail(body: str) -> str:
    try:
        return _VoyageErrorBody.model_validate_json(body).detail or body
    except ValidationError:
        return body
