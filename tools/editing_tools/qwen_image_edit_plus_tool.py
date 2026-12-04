from __future__ import annotations

"""Qwen Image Edit Plus backend used for targeted refinement.

Paper mapping: verifier failures are converted into one combined edit request
per round, with at most two rounds in the reported full EntityStory setting.
"""

import base64
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from datetime import datetime
from dotenv import load_dotenv

from tools.editing_tools.base_image_edit_tool import BaseImageEditTool
from models.config_utils import resolve_env_value

load_dotenv()


class QwenImageEditPlusTool(BaseImageEditTool):
    def __init__(self) -> None:
        self.api_key = resolve_env_value('ALIYUN_API_KEY')
        self.workspace_id = resolve_env_value('ALIYUN_WORKSPACE_ID')
        self.region = resolve_env_value('ALIYUN_REGION', 'cn-beijing')
        self.model = resolve_env_value('IMAGE_EDIT_MODEL', 'qwen-image-edit-plus')
        self.default_size = resolve_env_value('IMAGE_EDIT_SIZE', '1024*1024')
        self.default_n = int(resolve_env_value('IMAGE_EDIT_N', '1'))
        self.default_watermark = str(resolve_env_value('IMAGE_EDIT_WATERMARK', 'false')).lower() == 'true'
        self.default_prompt_extend = str(resolve_env_value('IMAGE_EDIT_PROMPT_EXTEND', 'true')).lower() == 'true'
        if not self.api_key or not self.workspace_id:
            raise ValueError('Missing ALIYUN_API_KEY or ALIYUN_WORKSPACE_ID for Qwen image edit tool.')
        self.endpoint = f'https://{self.workspace_id}.{self.region}.maas.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation'

    def edit(
        self,
        instruction: str,
        image_paths=None,
        image_urls=None,
        save_dir=None,
        save_stem=None,
    ):
        image_paths = image_paths or []
        image_urls = image_urls or []

        if not image_paths and not image_urls:
            raise ValueError("QwenImageEditPlusTool requires at least one input image.")

        content = []
        for image_path in image_paths:
            content.append({"image": self._encode_image_to_base64(image_path)})
        for image_url in image_urls:
            content.append({"image": image_url})
        content.append({"text": instruction})

        payload = {
            "model": self.model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": content,
                    }
                ]
            },
            "parameters": {
                "n": self.default_n,
                "size": self.default_size,
                "watermark": self.default_watermark,
                "prompt_extend": self.default_prompt_extend,
            },
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        response = requests.post(
            self.endpoint,
            headers=headers,
            json=payload,
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()

        output_urls = self._extract_output_urls(data)
        if not output_urls:
            raise ValueError(
                "Qwen image edit API returned no output image URL. "
                f"Response: {data}"
            )

        output_dir = Path(save_dir) if save_dir else self._default_save_dir(image_paths)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_paths = []
        stem = self._safe_name(save_stem or "qwen_edit")
        for index, output_url in enumerate(output_urls, start=1):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_path = output_dir / f"{stem}_{timestamp}_{index:02d}.png"
            self._download_image(output_url, output_path)
            saved_paths.append(str(output_path))

        return {
            "image_path": saved_paths[0],
            "image_paths": saved_paths,
            "image_url": output_urls[0],
            "image_urls": output_urls,
            "tool_name": "qwen_image_edit_plus",
            "model": self.model,
            "instruction": instruction,
            "source_image_paths": [str(path) for path in image_paths],
            "raw_response": data,
        }

    @staticmethod
    def _extract_output_urls(data: Dict[str, Any]) -> List[str]:
        urls: List[str] = []
        choices = data.get("output", {}).get("choices", [])
        if not isinstance(choices, list):
            return urls

        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message", {})
            if not isinstance(message, dict):
                continue
            contents = message.get("content", [])
            if not isinstance(contents, list):
                continue
            for content_item in contents:
                if not isinstance(content_item, dict):
                    continue
                image_url = content_item.get("image")
                if image_url:
                    urls.append(str(image_url))
        return urls

    @staticmethod
    def _default_save_dir(image_paths: List[str]) -> Path:
        if image_paths:
            return Path(image_paths[0]).resolve().parent / "edits"
        return Path("outputs") / "qwen_image_edits"

    @staticmethod
    def _safe_name(value: Any) -> str:
        text = re.sub(r'[\\/:*?"<>|]', "_", str(value or "qwen_edit").strip())
        return re.sub(r"\s+", "_", text)[:160]

    @staticmethod
    def _download_image(image_url: str, output_path: Path) -> None:
        response = requests.get(image_url, timeout=300)
        response.raise_for_status()
        output_path.write_bytes(response.content)

    def _encode_image_to_base64(self, image_path: str) -> str:
        path = Path(image_path)
        suffix = path.suffix.lower()
        mime = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.webp': 'image/webp',
        }.get(suffix, 'image/png')
        encoded = base64.b64encode(path.read_bytes()).decode('utf-8')
        return f'data:{mime};base64,{encoded}'
