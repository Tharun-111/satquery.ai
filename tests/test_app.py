"""Run the Streamlit UI with the same script and widget actions as the user."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "main.py"


class StreamlitWorkflowTest(unittest.TestCase):
    def start(self):
        app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        return app

    def test_single_image_demo(self):
        app = self.start()
        app.checkbox[0].check()
        app.button(key="analyze_image").click().run()
        self.assertFalse(app.exception)
        self.assertIn("mean_rgb", app.json[0].value)
        self.assertIn("Only pixel statistics", app.info[0].value)

    def test_change_demo(self):
        app = self.start()
        app.radio[0].set_value("Bi-Temporal Change Analysis")
        app.checkbox[0].check().run()
        app.button(key="analyze_change").click().run()
        self.assertFalse(app.exception)
        metrics = {item.label: item.value for item in app.metric}
        self.assertEqual(metrics["Changed pixels (%)"], "8.33%")
        self.assertEqual(metrics["Changed pixels"], "768")
        self.assertTrue(app.get("download_button"))

    def test_public_showcase_runs_without_external_inputs(self):
        with patch.dict(os.environ, {"SATQUERY_SAMPLE_ONLY": "1"}):
            with patch("agent.workflow.run_model", side_effect=AssertionError("model ran")):
                app = self.start()
                self.assertFalse(app.get("file_uploader"))
                self.assertFalse(app.text_area)
                self.assertFalse(app.checkbox)
                app.button(key="analyze_change").click().run()
                self.assertFalse(app.exception)
                metrics = {item.label: item.value for item in app.metric}
                self.assertEqual(metrics["Changed pixels (%)"], "8.33%")
                self.assertTrue(app.get("download_button"))

                app.radio[0].set_value("Single Image").run()
                self.assertFalse(app.get("file_uploader"))
                self.assertFalse(app.text_area)
                self.assertFalse(app.checkbox)
                app.button(key="analyze_image").click().run()
                self.assertFalse(app.exception)
                self.assertIn("mean_rgb", app.json[0].value)

    def test_missing_model_shows_measured_data(self):
        app = self.start()
        app.checkbox[0].check()
        app.checkbox[1].check()
        app.text_area[0].set_value("Describe this image")
        with patch("agent.workflow.run_model", side_effect=ImportError):
            app.button(key="analyze_image").click().run()
        self.assertFalse(app.exception)
        self.assertIn("mean_rgb", app.json[0].value)
        self.assertIn("not installed", app.warning[0].value)


if __name__ == "__main__":
    unittest.main()
