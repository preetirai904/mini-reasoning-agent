"""Model backends for the agent. Every backend implements ``generate(messages, stop) -> str``.

* ``hf``        - a local Hugging Face model, e.g. your GRPO-trained model in outputs/grpo/final
* ``openai``    - any OpenAI-compatible server: Ollama, vLLM, LM Studio, OpenAI
* ``anthropic`` - Claude models via the Anthropic Messages API
* ``scripted``  - replays fixed replies; used by tests and the offline demo
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod


class LLM(ABC):
    name = "base"

    @abstractmethod
    def generate(self, messages: list[dict], stop: list[str] | None = None, max_tokens: int = 512) -> str: ...


def _cut_at_stop(text: str, stop: list[str] | None) -> str:
    """Trim after the first stop string but KEEP the stop string (we need the closing tag)."""
    for s in stop or []:
        i = text.find(s)
        if i != -1:
            return text[: i + len(s)]
    return text


class HFLocalLLM(LLM):
    name = "hf"

    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def generate(self, messages, stop=None, max_tokens=512):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                      stop_strings=stop or None, tokenizer=self.tok,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return _cut_at_stop(text, stop)


class OpenAICompatLLM(LLM):
    name = "openai"

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None):
        self.model = model
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "ollama")

    def generate(self, messages, stop=None, max_tokens=512):
        import requests

        r = requests.post(f"{self.base_url}/chat/completions",
                          headers={"Authorization": f"Bearer {self.api_key}"},
                          json={"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": 0, "stop": stop}, timeout=180)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
        # OpenAI-style APIs drop the stop string itself; add the closing tag back if we stopped on it.
        if stop and "<tool>" in text and "</tool>" not in text:
            text += "</tool>"
        return text


class AnthropicLLM(LLM):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-5-5"):
        self.model = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    def generate(self, messages, stop=None, max_tokens=512):
        import requests

        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        chat = [m for m in messages if m["role"] != "system"]
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
                          json={"model": self.model, "system": system, "messages": chat,
                                "max_tokens": max_tokens, "stop_sequences": stop or []}, timeout=180)
        r.raise_for_status()
        data = r.json()
        text = "".join(b.get("text", "") for b in data["content"])
        if data.get("stop_reason") == "stop_sequence" and data.get("stop_sequence"):
            text += data["stop_sequence"]
        return text


class ScriptedLLM(LLM):
    """Returns pre-written replies in order. Makes agent runs reproducible without any model."""

    name = "scripted"

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def generate(self, messages, stop=None, max_tokens=512):
        self.calls.append([dict(m) for m in messages])
        return _cut_at_stop(self.replies.pop(0) if self.replies else "<answer>unknown</answer>", stop)


def build_llm(backend: str, model: str | None = None) -> LLM:
    if backend == "hf":
        return HFLocalLLM(model or "outputs/grpo/final")
    if backend == "openai":
        return OpenAICompatLLM(model or "qwen2.5:1.5b")
    if backend == "anthropic":
        return AnthropicLLM(model or "claude-sonnet-5-5")
    raise ValueError(f"Unknown backend '{backend}'. Use hf, openai or anthropic.")
