from __future__ import annotations

import json
import os
from typing import Any

import requests
from pydantic import ValidationError

from sggs.pipeline.evidence import EvidencePacket
from sggs.reviewer.base import BaseReviewer, ReviewDecision, ReviewResult


class OpenAICompatibleReviewer(BaseReviewer):
    """OpenAI-compatible constrained reviewer with strict JSON schema."""

    def __init__(self, max_retries: int = 2):
        self.max_retries = max_retries
        self.api_key = os.getenv("SGGS_LLM_API_KEY", "")
        self.base_url = os.getenv("SGGS_LLM_BASE_URL", "https://api.openai.com/v1")
        self.model = os.getenv("SGGS_LLM_MODEL", "gpt-4o-mini")

    def _enabled(self) -> bool:
        return bool(self.api_key)

    def review(self, packet: EvidencePacket) -> ReviewResult:
        if not self._enabled():
            return ReviewResult(decision=ReviewDecision.keep, evidence_ids=[], reason="no API key; fallback keep")

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        prompt = self._build_prompt(packet)
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a constrained grading reviewer. "
                        "Output valid JSON only with keys: decision, evidence_ids, reason. "
                        "decision must be one of keep/upgrade/downgrade."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }

        for _ in range(self.max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=40)
                resp.raise_for_status()
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
                parsed = self._parse_json(content)
                return ReviewResult.model_validate(parsed)
            except (requests.RequestException, KeyError, json.JSONDecodeError, ValidationError):
                continue

        return ReviewResult(decision=ReviewDecision.keep, evidence_ids=[], reason="reviewer failed; fallback keep")

    @staticmethod
    def _build_prompt(packet: EvidencePacket) -> str:
        summary = packet.summary(max_cases=3)
        return (
            "Review this grading packet and decide keep/upgrade/downgrade. "
            "Use only provided evidence.\n"
            f"packet={json.dumps(summary, ensure_ascii=False)}"
        )

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.replace("json", "", 1).strip()
        return json.loads(text)
