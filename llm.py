"""Pick the chat model for a run: Gemini, Groq, Mistral or the offline scripted model.

Every agent in a run shares the same model object, so all modes are compared
on the same model with the same settings. Gemini can use Vertex AI with
Application Default Credentials or the Gemini Developer API with an API key.
"""
from __future__ import annotations

import os

import config as cfg


def _vertex_ai_enabled() -> bool:
    """Use Vertex AI when explicitly enabled or when a GCP project is configured."""
    setting = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower()
    if setting in {"1", "true", "yes", "on"}:
        return True
    if setting in {"0", "false", "no", "off"}:
        return False
    return bool(os.getenv("GOOGLE_CLOUD_PROJECT", "").strip())


def resolve_llm(name: str | None = None) -> str:
    """'auto' becomes Gemini when Vertex AI or a Google API key is configured."""
    name = (name or cfg.DEFAULT_LLM).lower()
    if name == "auto":
        return "gemini" if gemini_configured() else "offline"
    if name not in ("gemini", "mistral", "groq", "offline"):
        raise ValueError(f"unknown LLM '{name}': use auto, gemini, groq, mistral or offline")
    return name


def _gemini_api_key() -> str:
    return os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()


def vertex_location() -> str:
    return os.getenv("GOOGLE_CLOUD_LOCATION", "").strip() or "us-central1"


def gemini_configured() -> bool:
    """Whether Vertex project settings or a Gemini API key are configured."""
    if _vertex_ai_enabled():
        return bool(os.getenv("GOOGLE_CLOUD_PROJECT", "").strip())
    return bool(_gemini_api_key())


def groq_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def mistral_configured() -> bool:
    return bool(os.getenv("MISTRAL_API_KEY", "").strip())

def model_label(name: str) -> str:
    if name == "gemini" and _vertex_ai_enabled():
        return f"vertexai/{cfg.GEMINI_MODEL}"
    return {
        "gemini": cfg.GEMINI_MODEL,
        "groq": cfg.GROQ_MODEL,
        "mistral": cfg.MISTRAL_MODEL,
        "offline": "teamflow-offline",
    }[name]


def get_model(name: str, *, slip_rate: float = 0.0, slip_mode: str = "random", seed: int = 0, time_scale: float = 1.0):
    """Build the chat model. Imports are inside so offline runs need no API packages configured."""
    if name == "offline":
        from offline_llm import OfflineChatModel

        return OfflineChatModel(slip_rate=slip_rate, slip_mode=slip_mode, seed=seed, time_scale=time_scale)

    if name == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {"model": cfg.GEMINI_MODEL, "temperature": cfg.TEMPERATURE, "max_retries": cfg.LLM_MAX_RETRIES}
        if _vertex_ai_enabled():
            project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
            if not project:
                raise RuntimeError(
                    "Vertex AI is enabled but GOOGLE_CLOUD_PROJECT is not set. "
                    "Configure the project and Application Default Credentials, or use GOOGLE_API_KEY."
                )
            kwargs.update({
                "vertexai": True,
                "project": project,
                "location": vertex_location(),
            })
        else:
            key = _gemini_api_key()
            if not key:
                raise RuntimeError(
                    "Gemini credentials are not configured. Set GOOGLE_API_KEY, or configure "
                    "Vertex AI with GOOGLE_GENAI_USE_VERTEXAI=true and GOOGLE_CLOUD_PROJECT."
                )
            kwargs["api_key"] = key
        if cfg.GEMINI_THINKING_LEVEL:
            kwargs["thinking_level"] = cfg.GEMINI_THINKING_LEVEL
        return ChatGoogleGenerativeAI(**kwargs)

    if name == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Put it in .env or run with --llm offline.")
        return ChatGroq(model=cfg.GROQ_MODEL, api_key=api_key, temperature=cfg.TEMPERATURE,
                        max_retries=cfg.LLM_MAX_RETRIES)

    if name == "mistral":
        from langchain_mistralai import ChatMistralAI

        api_key = os.getenv("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is not set. Put it in .env or environment.")
        return ChatMistralAI(
            model=cfg.MISTRAL_MODEL,
            api_key=api_key,
            temperature=cfg.TEMPERATURE,
            max_retries=cfg.LLM_MAX_RETRIES,
        )

    raise ValueError(f"unknown LLM '{name}'")
