"""Optional cloud LLM providers behind one tiny interface.

LLM_PROVIDER in .env selects:
  * none        (default) — no network calls; the system uses extractive answers
  * anthropic   — Claude via the official `anthropic` SDK (ANTHROPIC_API_KEY or `ant auth login`)
  * openai      — any OpenAI-compatible endpoint via the `openai` SDK
                  (OpenAI, Groq, OpenRouter, local Ollama) — OPENAI_API_KEY / OPENAI_BASE_URL

PRIVACY: when a cloud provider is enabled, the question and the RETRIEVED
PASSAGES (excerpts of your PDFs) are sent to that provider. Whole documents are
never sent. The UI shows this notice whenever a provider is active.

Every call fails soft: an exception is converted to `LLMError`, and the
pipelines then fall back to extractive mode and say so in the result.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str


class BaseProvider:
    name = "none"
    model = ""

    @property
    def available(self) -> bool:
        return False

    def generate(self, system: str, prompt: str, max_tokens: int = 1024,
                 sample: bool = False) -> LLMResponse:
        raise LLMError("No LLM provider configured")


class NoProvider(BaseProvider):
    pass


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def __init__(self):
        import anthropic
        self._anthropic = anthropic
        self.model = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")
        self.effort = os.getenv("ANTHROPIC_EFFORT", "low")
        self.client = anthropic.Anthropic(timeout=60.0, max_retries=2)

    @property
    def available(self) -> bool:
        return True

    def generate(self, system, prompt, max_tokens=1024, sample=False):
        a = self._anthropic
        try:
            # Current Claude models do not accept temperature/top_p; repeated calls
            # already sample, which is what the consistency check needs.
            resp = self.client.beta.messages.create(
                model=self.model, max_tokens=max(max_tokens, 2048), system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
        except a.AuthenticationError as e:
            raise LLMError("Anthropic authentication failed — check ANTHROPIC_API_KEY") from e
        except a.RateLimitError as e:
            raise LLMError("Anthropic rate limit reached — try again later") from e
        except a.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise LLMError("Cannot reach the Anthropic API (network)") from e
        if resp.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not text:
            raise LLMError("Empty response from Anthropic")
        return LLMResponse(text=text, model=resp.model, provider=self.name)


class OpenAICompatibleProvider(BaseProvider):
    name = "openai"

    def __init__(self):
        import openai
        self._openai = openai
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.client = openai.OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None,
                                    api_key=os.getenv("OPENAI_API_KEY") or "not-needed",
                                    timeout=60.0, max_retries=2)

    @property
    def available(self) -> bool:
        return True

    def generate(self, system, prompt, max_tokens=1024, sample=False):
        try:
            resp = self.client.chat.completions.create(
                model=self.model, max_tokens=max_tokens,
                temperature=1.0 if sample else 0.0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
            )
        except self._openai.OpenAIError as e:
            raise LLMError(f"OpenAI-compatible API error: {e}") from e
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise LLMError("Empty response from the OpenAI-compatible endpoint")
        return LLMResponse(text=text, model=self.model, provider=self.name)


def get_provider(name: str | None = None) -> BaseProvider:
    name = (name or os.getenv("LLM_PROVIDER", "none")).strip().lower()
    try:
        if name == "anthropic":
            return AnthropicProvider()
        if name in ("openai", "openai_compatible", "groq", "ollama"):
            return OpenAICompatibleProvider()
    except Exception:  # missing SDK or bad config -> safe fallback
        return NoProvider()
    return NoProvider()
