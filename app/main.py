"""Streamlit entry point for the SatQuery AI demo."""

import logging
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from agent.workflow import MODEL_NAMES, Mode, run_model, select_task
from processing.workflows import (
    SUPPORTED, compare_observations, decode_observation, demo_observations,
    image_statistics, png_bytes,
)

logger = logging.getLogger(__name__)


def load_input(label, key):
    file = st.file_uploader(label, type=SUPPORTED, key=key)
    if file is None:
        return None
    try:
        return decode_observation(file.name, file.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return None


def show_observation(observation):
    if observation is not None:
        st.image(observation.image, caption=observation.name)
        st.caption(
            f"{observation.image.width} × {observation.image.height} pixels • "
            f"{observation.bands} source bands • {observation.source_format}"
        )


def show_change(demo):
    before_col, after_col = st.columns(2)
    samples = demo_observations() if demo else (None, None)
    with before_col:
        before = samples[0] if demo else load_input("Before image", "before")
        show_observation(before)
    with after_col:
        after = samples[1] if demo else load_input("After image", "after")
        show_observation(after)

    st.caption(
        "Compare pre-aligned crops from similar sensors and conditions. Red highlights "
        "pixel differences, not verified real-world changes. This does not register images."
    )
    threshold = st.slider("Minimum RGB channel difference", 1, 255, 30)
    if st.button("Analyze change", key="analyze_change"):
        if before is None or after is None:
            st.warning("Provide a valid before and after image.")
            return
        try:
            result = compare_observations(before, after, threshold)
        except ValueError as exc:
            st.error(str(exc))
            return
        columns = st.columns(3)
        columns[0].metric("Changed pixels (%)", f"{result['change_percentage']:.2f}%")
        columns[1].metric("Changed pixels", result["changed_pixels"])
        columns[2].metric("Total pixels", result["total_pixels"])
        st.image(result["overlay"], caption="Red overlay on the after image")
        st.download_button(
            "Download overlay (PNG)", png_bytes(result["overlay"]),
            "satquery-change-overlay.png", "image/png",
        )


def show_single(mode, demo, *, sample_only=False):
    observation = demo_observations()[0] if demo else load_input("Upload image", "image")
    show_observation(observation)
    query, use_model = "", False
    if not sample_only:
        query = st.text_area(
            "Question or description",
            placeholder="Example: Describe this scene or find buildings.",
        )
        use_model = st.checkbox(
            "Run a pretrained AI model (optional)",
            help="Requires optional dependencies and model weights on first use.",
        )
    if not st.button("Analyze image", key="analyze_image"):
        return
    if observation is None:
        st.warning("Provide a valid image first.")
        return
    st.subheader("Measured image evidence")
    st.json(image_statistics(observation))
    if not use_model:
        if sample_only:
            st.info("Only pixel statistics were calculated. The public demo does not run pretrained models.")
        else:
            st.info("Only pixel statistics were calculated. Enable a model to attempt image interpretation.")
        return
    if not query.strip():
        st.warning("Enter a question or description to run the model.")
        return
    task = select_task(mode, query)
    specialist = MODEL_NAMES[task]
    try:
        with st.spinner(f"Running {specialist}…"):
            result = run_model(task, observation, query.strip())
    except ImportError:
        st.warning("Model dependencies are not installed. See the README for optional model setup.")
        return
    except Exception:
        logger.exception("SatQuery specialist failed: %s", task)
        st.error("The model could not complete inference. Pixel statistics are still available.")
        return
    st.subheader(specialist)
    st.write(result["answer"])
    st.caption("Pretrained model output is exploratory and may be wrong. It is not a validated survey or emergency assessment.")
    if "regions" in result:
        st.json(result["regions"])
    if "classifications" in result:
        st.json(result["classifications"])
    if result.get("evidence"):
        st.write(result["evidence"])


def main():
    st.set_page_config(page_title="SatQuery AI", page_icon="🛰️", layout="wide")
    st.title("🛰️ SatQuery AI")
    sample_only = os.getenv("SATQUERY_SAMPLE_ONLY") == "1"
    if sample_only:
        st.write("Compare synthetic image previews and see how pixel-level change is measured.")
        st.info("Sample-only demo: image uploads, free-text queries, and model downloads are disabled.")
        choices = [Mode.CHANGE.value, Mode.SINGLE.value]
        demo = True
    else:
        st.write("Explore satellite imagery, compare pre-aligned observations, or try a pretrained vision model.")
        choices = [mode.value for mode in Mode]
    mode = Mode(st.radio("Choose analysis type", choices, horizontal=True))
    if not sample_only:
        demo = st.checkbox("Use built-in synthetic demo images", value=False)
    if mode == Mode.CHANGE:
        show_change(demo)
    else:
        show_single(mode, demo, sample_only=sample_only)


main()
