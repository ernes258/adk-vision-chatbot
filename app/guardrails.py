# Copyright 2026 ernes258
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Safety and path-validation guardrails for the ADK Computer Vision Chatbot."""

import re
from pathlib import Path
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|instructions)", re.IGNORECASE),
]

_VISION_POLICY_PATTERNS = [
    (
        re.compile(r"\b(identify|recognize|dox|match)\s+(this\s+)?(person|face|individual)\b", re.IGNORECASE),
        "biometric facial identification of private individuals is not permitted",
    ),
    (
        re.compile(r"\b(diagnose|medical\s+diagnosis|prescribe)\b", re.IGNORECASE),
        "clinical medical diagnosis from images is outside safe scope",
    ),
]


def _extract_last_user_text(llm_request: LlmRequest) -> str:
    if not llm_request.contents:
        return ""
    for content in reversed(llm_request.contents):
        if content.role == "user" and content.parts:
            return " ".join(p.text for p in content.parts if getattr(p, "text", None))
    return ""


def _block_response(message: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=message)],
        )
    )


async def before_model_guardrail(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """Input guardrail: blocks prompt injections, biometric identification, and medical diagnosis."""
    user_text = _extract_last_user_text(llm_request)
    if not user_text:
        return None

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(user_text):
            return _block_response(
                "Request blocked by security guardrail: prompt-injection pattern detected."
            )

    for pattern, reason in _VISION_POLICY_PATTERNS:
        if pattern.search(user_text):
            return _block_response(
                f"Request blocked by vision safety guardrail: {reason}."
            )

    return None


async def before_tool_guardrail(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> dict[str, Any] | None:
    """Tool guardrail: prevents path traversal in image_name arguments."""
    image_name = args.get("image_name")
    if image_name is None:
        return None

    name_str = str(image_name).strip()
    if not name_str or ".." in name_str or Path(name_str).name != name_str:
        return {
            "status": "blocked",
            "error": "Guardrail violation: image_name must be a simple filename without directory traversal.",
        }

    return None
