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

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from app.agent import app, root_agent
from app.guardrails import before_model_guardrail, before_tool_guardrail
from app.tools import analyze_image_properties, crop_and_save_roi, list_sample_images


def test_agent_structure() -> None:
    assert app.name == "app"
    assert root_agent.name == "computer_vision_agent"
    assert len(root_agent.tools) == 4


def test_sample_images_and_cv_stats() -> None:
    listed = list_sample_images()
    assert listed["status"] == "success"
    assert "geometric_scene.png" in listed["sample_images"]
    assert "quarterly_chart.png" in listed["sample_images"]

    stats = analyze_image_properties("geometric_scene.png")
    assert stats["status"] == "success"
    assert stats["width"] == 640
    assert stats["height"] == 400
    assert len(stats["dominant_colors"]) == 3


@pytest.mark.asyncio
async def test_crop_and_save_roi() -> None:
    ctx = SimpleNamespace(save_artifact=AsyncMock(return_value=1))
    res = await crop_and_save_roi("geometric_scene.png", 40, 60, 220, 240, ctx)
    assert res["status"] == "success"
    assert res["version"] == 1
    assert res["bytes"] > 0
    ctx.save_artifact.assert_awaited_once()


@pytest.mark.asyncio
async def test_vision_guardrails() -> None:
    ctx = MagicMock()
    req_bio = LlmRequest(
        contents=[types.Content(role="user", parts=[types.Part.from_text(text="Identify this person's face")])]
    )
    blocked = await before_model_guardrail(ctx, req_bio)
    assert blocked is not None
    assert "vision safety guardrail" in blocked.content.parts[0].text

    tool = MagicMock()
    tool.name = "analyze_image_properties"
    tool_blocked = await before_tool_guardrail(tool, {"image_name": "../secret.png"}, ctx)
    assert tool_blocked is not None
    assert tool_blocked["status"] == "blocked"
