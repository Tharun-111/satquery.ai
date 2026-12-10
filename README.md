# SatQuery AI

A Streamlit workbench for exploring remote-sensing image previews and comparing
pre-aligned observations. The default setup runs locally without model weights,
API keys, a GPU, or an external service once dependencies are installed.

## Run it locally

Use Python 3.11 or 3.12:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```

Open the local URL printed by Streamlit. For a quick check, select **Bi-Temporal
Change Analysis**, turn on **Use built-in synthetic demo images**, and select
**Analyze change**. At the default threshold, the demo reports **768 changed
pixels of 9,216 (8.33%)** and provides a downloadable overlay.

## Public showcase mode

Set `SATQUERY_SAMPLE_ONLY=1` before starting Streamlit to use the built-in
previews only. The service shows image statistics and change analysis without
uploads, free-text queries, or pretrained model downloads. Keep this setting
enabled for an internet-facing demo; the included `render.yaml` enables it.
The free demo uses no database or persistent disk. On Render, check
`/_stcore/health` and then run **Analyze change** in the browser: the default
synthetic pair should return **8.33%**. This mode is not a hosted inference
service or a way to analyze private images.

## Workflows

| Mode | Available in the base installation | Optional pretrained specialist |
| --- | --- | --- |
| Single Image | Image preview, dimensions, and RGB statistics | BLIP captioning or visual question answering; spatial queries use Grounding DINO |
| Object Detection | Image preview and RGB statistics | Grounding DINO text-guided region detection |
| Disaster Analysis | Image preview and RGB statistics | CLIP zero-shot screening |
| Bi-Temporal Change Analysis | Pixel difference counts, fraction, and downloadable overlay | Not required |

To try a pretrained specialist, install `requirements-models.txt` in the same
virtual environment, restart the app, and enable **Run a pretrained AI model** in
the corresponding single-image mode:

```bash
python -m pip install -r requirements-models.txt
```

First use downloads weights from Hugging Face when not already cached.
Inference can be slow on CPU and uses additional memory. The default app does
not download models. If a model does not run, measured pixel evidence remains
available. A pretrained classification score or bounding box is not a survey
measurement, emergency assessment, or guarantee that the feature is present.

## Input and interpretation

- Use single-frame 8-bit PNG, JPEG, or TIFF previews with no transparent pixels.
  Uploads are limited to 20 MiB and 8 million pixels per image.
- For GeoTIFF, multispectral, or SAR data, export a suitable 8-bit preview
  before upload. This version does not interpret geographic coordinates,
  sensor physics, or nodata masks. Georeferenced TIFFs are rejected rather
  than silently discarding their metadata.
- Export both dates to the **same grid, dimensions, and color scaling** before
  comparing them. The app rejects mismatched dimensions but does not register
  images or prove their alignment. The threshold is applied to the maximum
  RGB channel difference; percent changed is a pixel fraction, not ground
  area. Lighting, clouds, seasonal effects, and misalignment can all produce
  differences.
- The built-in images are synthetic examples, not satellite measurements.

## Code map and checks

- `app/main.py`: Streamlit controls and result presentation.
- `processing/workflows.py`: In-memory decoding, measured statistics, demo
  generation, and pixel comparison.
- `agent/workflow.py`: Explicit mode selection, deterministic query routing,
  and lazy optional inference.
- `models/`: Existing specialist implementations, loaded only when requested.
- `tests/`: Workflow unit tests and Streamlit entry-point checks.

```bash
python -m unittest discover -s tests -v
```
