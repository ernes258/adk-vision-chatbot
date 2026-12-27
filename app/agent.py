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

"""ADK Computer Vision Chatbot supporting multimodal uploads and CV analysis tools."""

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from .config import MODEL_NAME, configure_genai_env
from .guardrails import before_model_guardrail, before_tool_guardrail
from .tools import (
    analyze_image_properties,
    crop_and_save_roi,
    list_sample_images,
    load_sample_image_for_inspection,
)

configure_genai_env()

root_agent = Agent(
    name="computer_vision_agent",
    model=Gemini(
        model=MODEL_NAME,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    description="Computer Vision chatbot for visual understanding, OCR, color/edge analysis, and ROI cropping.",
    instruction=(
        "You are a Computer Vision assistant built with Google ADK.\n"
        "Capabilities:\n"
        "1. When the user uploads an image in chat, analyze objects, text (OCR), charts, layout, and colors.\n"
        "2. When testing without uploads, use `list_sample_images`, `analyze_image_properties`, "
        "`load_sample_image_for_inspection`, and `crop_and_save_roi` on images in `sample_images/`.\n"
        "3. Report quantitative visual metrics (resolution, brightness, contrast, edge density, dominant hex colors) "
        "alongside clear visual descriptions."
    ),
    tools=[
        list_sample_images,
        analyze_image_properties,
        crop_and_save_roi,
        load_sample_image_for_inspection,
    ],
    before_model_callback=before_model_guardrail,
    before_tool_callback=before_tool_guardrail,
)

app = App(
    root_agent=root_agent,
    name="app",
)
