# ADK Computer Vision Chatbot

Open-source **Computer Vision & Multimodal Chatbot** built with **Google Agent Development Kit (ADK)**.

## Features

- **Multimodal Image Chat**: Upload any image directly in `adk web` / `agents-cli playground` for object detection, OCR, chart reading, and visual Q&A.
- **Built-in CV Analysis Tools (`app/vision_utils.py`, `app/tools.py`)**:
  - `list_sample_images`: Lists ready-to-test synthetic images in `sample_images/` (`geometric_scene.png`, `quarterly_chart.png`).
  - `analyze_image_properties`: Computes resolution, aspect ratio, mean brightness, contrast, edge density, and top dominant colors (hex + %).
  - `crop_and_save_roi`: Crops a bounding box and saves it as an ADK session artifact.
- **Guardrails (`app/guardrails.py`)**:
  - `before_model_callback`: Blocks prompt injections, biometric facial identification, and clinical medical diagnosis requests.
  - `before_tool_callback`: Prevents directory/path traversal in image filename arguments.

## Quick Start

1. **Install dependencies**:
   ```bash
   uv sync --dev
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   # Add your GOOGLE_API_KEY in .env
   ```

3. **Launch the ADK Web Chatbot**:
   ```bash
   uv run adk web
   ```
   Or using `agents-cli`:
   ```bash
   agents-cli playground
   ```

4. **Run unit tests**:
   ```bash
   uv run pytest tests/unit
   ```

## Example Prompts

- *"List the sample images and analyze the pixel properties and dominant colors of `quarterly_chart.png`."*
- *"Crop the blue square from `geometric_scene.png` (x1=35, y1=55, x2=225, y2=245) and save it as an artifact."*
- *(Attach any photo or screenshot in ADK Web)* *"Extract all text from this image and summarize the layout."*

## License

Apache-2.0
