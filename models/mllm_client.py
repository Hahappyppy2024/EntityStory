from __future__ import annotations

# Multimodal language-model clients used for image-aware verification and
# orchestration. Local images are encoded only when the backend needs them.

import base64
import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from models.config_utils import resolve_env_value

load_dotenv()


OLLAMA_NO_THINK_PREFIX = (
    "/no_think\n"
    "Return only the final answer. Do not show reasoning. "
    "Do not explain. Do not include thinking text.\n\n"
)


class OpenAIMLLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.api_key = (
            api_key
            or resolve_env_value("MLLM_API_KEY")
            or resolve_env_value("ALIYUN_API_KEY")
        )
        self.base_url = (
            base_url
            or resolve_env_value("MLLM_BASE_URL")
            or resolve_env_value("ALIYUN_BASE_URL")
        )
        self.model = model or resolve_env_value("MLLM_MODEL", "qwen3.5-omni-flash")

        if not self.api_key:
            raise ValueError("Missing MLLM API KEY")
        if not self.base_url:
            raise ValueError("Missing MLLM BASE URL")

        print("\n========== MLLM CONFIG ==========")
        print("API KEY:", "FOUND")
        print("BASE URL:", self.base_url)
        print("MODEL:", self.model)
        print("=================================\n")

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Optional[List[str]] = None,
        temperature: float = 0.2,
    ) -> str:
        content = [{"type": "text", "text": user_prompt}]

        for image_path in image_paths or []:
            if image_path:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": self._path_to_data_url(image_path),
                        },
                    }
                )

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        )

        output = response.choices[0].message.content or ""

        print("\n========== RAW MLLM RESPONSE ==========")
        print(output)
        print("=======================================\n")

        return output.strip()

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Optional[List[str]] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        json_prompt = (
            "Return JSON only. No markdown. No explanation. No reasoning. "
            "No extra text before or after the JSON.\n\n"
            + user_prompt
        )
        output = self.chat(
            system_prompt,
            json_prompt,
            image_paths=image_paths,
            temperature=temperature,
        )
        return self._extract_json(output)

    def _path_to_data_url(self, image_path: str) -> str:
        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")

        return f"data:{mime};base64,{encoded}"

    def _extract_json(self, text: str) -> Dict[str, Any]:
        cleaned = text.strip().replace("```json", "").replace("```", "").strip()

        try:
            return json.loads(cleaned)
        except Exception:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                return json.loads(match.group())
            raise ValueError("Cannot parse JSON from MLLM output:\n" + cleaned)


class OllamaMLLMClient:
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
                "Ollama MLLM backend requires the ollama package. Install it with: pip install ollama"
            ) from exc

        self._chat = chat
        self.model = model or resolve_env_value("OLLAMA_MLLM_MODEL") or resolve_env_value(
            "OLLAMA_MODEL",
            "qwen3.6:35b",
        )
        self.num_ctx = int(num_ctx or resolve_env_value("OLLAMA_NUM_CTX", "4096"))
        self.num_predict = int(resolve_env_value("OLLAMA_NUM_PREDICT", "1024"))
        self.keep_alive = keep_alive if keep_alive is not None else resolve_env_value(
            "OLLAMA_KEEP_ALIVE",
            "0",
        )

        print("\n========== LOCAL MLLM CONFIG ==========")
        print("BACKEND: ollama")
        print("MODEL:", self.model)
        print("NUM_CTX:", self.num_ctx)
        print("NUM_PREDICT:", self.num_predict)
        print("KEEP_ALIVE:", self.keep_alive)
        print("=======================================\n")

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Optional[List[str]] = None,
        temperature: float = 0.2,
    ) -> str:
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_message: Dict[str, Any] = {
            "role": "user",
            "content": OLLAMA_NO_THINK_PREFIX + user_prompt,
        }

        valid_image_paths = [str(Path(path)) for path in image_paths or [] if path]

        for image_path in valid_image_paths:
            if not Path(image_path).exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

        if valid_image_paths:
            user_message["images"] = valid_image_paths

        messages.append(user_message)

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

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"Ollama MLLM returned empty content for model={self.model}.")

        print("\n========== RAW LOCAL MLLM RESPONSE ==========")
        print(content)
        print("=============================================\n")

        return content.strip()

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Optional[List[str]] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        json_prompt = (
            "Return JSON only. No markdown. No explanation. No reasoning. "
            "No extra text before or after the JSON.\n\n"
            + user_prompt
        )

        output = self.chat(
            system_prompt,
            json_prompt,
            image_paths=image_paths,
            temperature=temperature,
        )

        return self._extract_json(output)

    def _extract_json(self, text: str) -> Dict[str, Any]:
        cleaned = text.strip().replace("```json", "").replace("```", "").strip()

        try:
            return json.loads(cleaned)
        except Exception:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                return json.loads(match.group())
            raise ValueError("Cannot parse JSON from local MLLM output:\n" + cleaned)


class MLLMClient:
    def __new__(
        cls,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        backend: str | None = None,
    ):
        selected_backend = (
            backend
            or os.getenv("MLLM_BACKEND")
            or os.getenv("LLM_BACKEND", "openai")
        ).strip().lower()

        if selected_backend == "ollama":
            return OllamaMLLMClient(model=model)

        if selected_backend in {"openai", "api", "aliyun"}:
            return OpenAIMLLMClient(api_key=api_key, base_url=base_url, model=model)

        raise ValueError(f"Unsupported MLLM_BACKEND: {selected_backend}")
