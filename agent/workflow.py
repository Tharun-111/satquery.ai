"""Dispatch to existing model implementations only when explicitly enabled."""

from enum import Enum
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.router import route_query
from processing.workflows import Observation


class Mode(str, Enum):
    SINGLE = "Single Image"
    OBJECT = "Object Detection"
    DISASTER = "Disaster Analysis"
    CHANGE = "Bi-Temporal Change Analysis"


MODEL_NAMES = {
    "captioning": "BLIP captioning",
    "vqa": "BLIP visual question answering",
    "grounding": "Grounding DINO",
    "disaster": "CLIP zero-shot classification",
}


def select_task(mode: Mode, query: str) -> str:
    if mode == Mode.CHANGE:
        return "change"
    if mode == Mode.OBJECT:
        return "grounding"
    if mode == Mode.DISASTER:
        return "disaster"
    return route_query(query, image_count=1).task


@lru_cache(maxsize=4)
def _model(task):
    if task == "captioning":
        from models.caption_model import create_caption_model
        return create_caption_model().describe
    if task == "vqa":
        from models.vqa.vqa_model import create_vqa_model
        return create_vqa_model().answer
    if task == "grounding":
        from models.grounding.grounding_model import create_grounding_model
        return create_grounding_model().ground
    if task == "disaster":
        from models.disaster_model import create_disaster_model
        return create_disaster_model().analyze
    raise ValueError("Unknown specialist workflow.")


def run_model(task: str, observation: Observation, query: str) -> dict:
    # Existing model interfaces accept paths. A private directory keeps them independent
    # of the uploaded filename, other sessions, working directory, and future reruns.
    with TemporaryDirectory(prefix="satquery-") as directory:
        path = Path(directory) / "observation.png"
        observation.image.save(path)
        result = _model(task)(str(path), query)
    if result.get("error") or result.get("success") is False:
        raise RuntimeError("Specialist inference did not complete.")
    return result
