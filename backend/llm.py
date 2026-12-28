"""
llm.py — talks to a locally-running Ollama server. No API key, no per-call cost,
no data leaves your machine.
"""
import requests

import config


class LLMError(Exception):
    """Ollama could not answer. The message is safe to show to the user."""


def is_running() -> bool:
    try:
        requests.get(config.OLLAMA_TAGS_URL, timeout=2)
        return True
    except Exception:
        return False


def list_models() -> list[str]:
    try:
        resp = requests.get(config.OLLAMA_TAGS_URL, timeout=3)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return []


def ask(prompt: str, model: str = None) -> str:
    model = model or config.DEFAULT_MODEL
    try:
        resp = requests.post(
            config.OLLAMA_GENERATE_URL,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=180,
        )
    except requests.Timeout:
        raise LLMError(f"{model} took too long to answer. Try a smaller model or fewer chunks.")
    except requests.RequestException:
        raise LLMError("Lost the connection to Ollama.")
    if resp.status_code == 404:
        raise LLMError(f"Model '{model}' is not installed. Run `ollama pull {model}`.")
    if not resp.ok:
        raise LLMError(f"Ollama returned an error (HTTP {resp.status_code}).")
    return resp.json()["response"].strip()
