from __future__ import annotations

# Text-only language-model clients used by the Memory Architect and Prompt
# Engineer. Backend selection is controlled by the local environment.

import json
import os
import re
from typing import Any, Dict

from dotenv import load_dotenv
from openai import OpenAI

from models.config_utils import resolve_env_value

load_dotenv()


OLLAMA_NO_THINK_PREFIX = (
    "/no_think\n"
    "Return only the final answer. Do not show reasoning. "
    "Do not explain. Do not include thinking text.\n\n"
)


class BaseLLMClient:
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_retries: int = 2,
    ) -> str:
        raise NotImplementedError

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        json_prompt = (
            "Return JSON only. No markdown. No explanation. No reasoning. "
            "No extra text before or after the JSON.\n\n"
            + user_prompt
        )
        content = self.chat(system_prompt, json_prompt, temperature)
        return self._extract_json(content)

    def _extract_json(self, text: str) -> Dict[str, Any]:
        cleaned = re.sub(r"^```json|^```|```$", "", text.strip(), flags=re.MULTILINE).strip()
        try:
            return json.loads(cleaned)
        except Exception:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                raise ValueError(f"Cannot parse JSON from LLM output:\n{cleaned}")
            return json.loads(match.group(0))


class OpenAILLMClient(BaseLLMClient):
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.api_key = api_key or resolve_env_value("LLM_API_KEY") or resolve_env_value("ALIYUN_API_KEY")
        self.base_url = base_url or resolve_env_value("LLM_BASE_URL") or resolve_env_value("ALIYUN_BASE_URL")
        self.model = model or resolve_env_value("LLM_MODEL", "qwen-plus")

        if not self.api_key:
            raise ValueError("Missing LLM API key. Please set LLM_API_KEY or ALIYUN_API_KEY.")
        if not self.base_url:
            raise ValueError("Missing LLM base url. Please set LLM_BASE_URL or ALIYUN_BASE_URL.")

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_retries: int = 2,
    ) -> str:
        last_error: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )

                if not getattr(resp, "choices", None):
                    raise RuntimeError("LLM API returned no choices.")

                choice = resp.choices[0]
                content = getattr(choice.message, "content", None)

                if isinstance(content, str) and content.strip():
                    return content.strip()

                raise RuntimeError(
                    "LLM API returned empty final content: "
                    f"model={self.model}, "
                    f"finish_reason={getattr(choice, 'finish_reason', None)}"
                )

            except Exception as exc:
                last_error = exc
                if attempt < max_retries:
                    print(
                        "[LLMClient] Empty or failed response; retrying "
                        f"{attempt + 1}/{max_retries}: {exc}"
                    )
                    continue
                break

        raise RuntimeError("LLM request failed after retries.") from last_error


class OllamaLLMClient(BaseLLMClient):
    def __init__(
        self,
        model: str | None = None,
        num_ctx: int | None = None,
        keep_alive: str | int | None = None,
    ):
        try:
            from ollama import chat
        except ImportError as exc:
            raise ImportError(
                "Ollama backend requires the ollama package. Install it with: pip install ollama"
            ) from exc

        self._chat = chat
        self.model = model or resolve_env_value("OLLAMA_MODEL", "qwen3.6:35b")
        self.num_ctx = int(num_ctx or resolve_env_value("OLLAMA_NUM_CTX", "4096"))
        self.num_predict = int(resolve_env_value("OLLAMA_NUM_PREDICT", "1024"))
        self.keep_alive = keep_alive if keep_alive is not None else resolve_env_value("OLLAMA_KEEP_ALIVE", "0")

        print("\n========== LOCAL LLM CONFIG ==========")
        print("BACKEND: ollama")
        print("MODEL:", self.model)
        print("NUM_CTX:", self.num_ctx)
        print("NUM_PREDICT:", self.num_predict)
        print("KEEP_ALIVE:", self.keep_alive)
        print("======================================\n")

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_retries: int = 2,
    ) -> str:
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": OLLAMA_NO_THINK_PREFIX + user_prompt})

        last_error: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                try:
                    response = self._chat(
                        model=self.model,
                        messages=messages,
                        options={
                            "temperature": temperature,
                            "num_ctx": self.num_ctx,
                            "num_predict": self.num_predict,
                        },
                        keep_alive=self.keep_alive,
                        think=False,
                    )
                except TypeError:
                    response = self._chat(
                        model=self.model,
                        messages=messages,
                        options={
                            "temperature": temperature,
                            "num_ctx": self.num_ctx,
                            "num_predict": self.num_predict,
                        },
                        keep_alive=self.keep_alive,
                    )

                message = getattr(response, "message", None)
                content = None

                if message is not None:
                    content = getattr(message, "content", None)
                    if content is None and isinstance(message, dict):
                        content = message.get("content")

                if isinstance(content, str) and content.strip():
                    return content.strip()

                raise RuntimeError(f"Ollama returned empty content for model={self.model}.")

            except Exception as exc:
                last_error = exc
                if attempt < max_retries:
                    print(
                        "[OllamaLLMClient] Empty or failed response; retrying "
                        f"{attempt + 1}/{max_retries}: {exc}"
                    )
                    continue
                break

        raise RuntimeError("Ollama request failed after retries.") from last_error


class LLMClient:
    def __new__(
        cls,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        backend: str | None = None,
    ):
        selected_backend = (backend or os.getenv("LLM_BACKEND", "openai")).strip().lower()

        if selected_backend == "ollama":
            return OllamaLLMClient(model=model)

        if selected_backend in {"openai", "api", "aliyun"}:
            return OpenAILLMClient(api_key=api_key, base_url=base_url, model=model)

        raise ValueError(f"Unsupported LLM_BACKEND: {selected_backend}")
