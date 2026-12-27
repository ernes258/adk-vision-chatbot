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

"""Configuration helpers for the ADK Computer Vision Chatbot."""

import logging
import os

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("ADK_MODEL", "gemini-flash-latest")


def configure_genai_env() -> None:
    """Configure Google GenAI environment for either AI Studio or Vertex AI."""
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"
    has_api_key = bool(os.getenv("GOOGLE_API_KEY"))

    if has_api_key and not use_vertex:
        os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "False")
        return

    if use_vertex or not has_api_key:
        try:
            import google.auth

            _, project_id = google.auth.default()
            if project_id:
                os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)
                os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
                os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "True")
        except Exception as exc:
            logger.debug("GCP ADC not configured (%s); expecting GOOGLE_API_KEY in .env", exc)
