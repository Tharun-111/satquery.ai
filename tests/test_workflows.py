import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from agent.workflow import Mode, run_model, select_task
from processing.workflows import (
    Observation, compare_observations, decode_observation, demo_observations,
    image_statistics, png_bytes,
)


class CoreWorkflowsTest(unittest.TestCase):
    def test_valid_image_and_coordinates(self):
        source = Image.new("RGB", (8, 9), (17, 50, 130))
        observation = decode_observation("example.PNG", png_bytes(source))
        self.assertEqual(image_statistics(observation)["mean_rgb"], [17, 50, 130])
        self.assertEqual(observation.image.size, (8, 9))

    def test_invalid_file_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "corrupt"):
            decode_observation("bad.png", b"not an image")
        with self.assertRaisesRegex(ValueError, "extension"):
            decode_observation("bad.jpg", png_bytes(Image.new("RGB", (8, 9))))

    def test_transparency_is_not_counted_as_imagery(self):
        with self.assertRaisesRegex(ValueError, "transparent"):
            decode_observation("mask.png", png_bytes(Image.new("RGBA", (8, 9))))

    def test_change_rejects_mismatched_dimensions(self):
        before, _ = demo_observations()
        after = Observation("small.png", Image.new("RGB", (2, 3)), "PNG", 3)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            compare_observations(before, after)

    def test_identical_images_have_no_change(self):
        before, _ = demo_observations()
        self.assertEqual(compare_observations(before, before)["changed_pixels"], 0)

    def test_demo_change_and_png_overlay(self):
        before, after = demo_observations()
        result = compare_observations(before, after)
        self.assertEqual(result["changed_pixels"], 768)
        self.assertEqual(result["total_pixels"], 9_216)
        self.assertAlmostEqual(result["change_percentage"], 8.33333, places=4)
        self.assertTrue(png_bytes(result["overlay"]).startswith(b"\x89PNG"))
        self.assertEqual(compare_observations(before, after, 255)["changed_pixels"], 0)

    def test_optional_model_uses_private_preview_and_cleans_up(self):
        seen_paths = []
        observation, _ = demo_observations()

        def fake_model(path, query):
            self.assertEqual(query, "Describe this image")
            preview = Path(path)
            self.assertTrue(preview.exists())
            self.assertEqual(preview.name, "observation.png")
            seen_paths.append(preview)
            return {"answer": "mock caption"}

        with patch("agent.workflow._model", return_value=fake_model):
            self.assertEqual(run_model("captioning", observation, "Describe this image")["answer"], "mock caption")
        self.assertFalse(seen_paths[0].exists())

    def test_explicit_mode_overrides_query_keywords(self):
        self.assertEqual(select_task(Mode.OBJECT, "Describe this image"), "grounding")
        self.assertEqual(select_task(Mode.DISASTER, "What is this?"), "disaster")
        self.assertEqual(select_task(Mode.SINGLE, "Describe this scene"), "captioning")
        self.assertEqual(select_task(Mode.CHANGE, "What is this?"), "change")


if __name__ == "__main__":
    unittest.main()
