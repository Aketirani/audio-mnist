import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from src.gui import GUI


class TestGUI(unittest.TestCase):
    def test_shell_logger_captures_gui_output(self):
        gui = GUI.__new__(GUI)
        gui.output_text = Mock()
        with patch.dict(os.environ, {"AUDIOMNIST_LOG": "1"}), redirect_stdout(io.StringIO()) as output:
            gui.log("Completed.\n")
        self.assertEqual(output.getvalue(), "Completed.\n")
        gui.output_text.insert.assert_called_once()

    def test_numbered_stage_headers_preserve_progress(self):
        import queue
        import time

        gui = GUI.__new__(GUI)
        gui.started = time.monotonic()
        gui.stages = ["Data Splitting", "Model Prediction", "Save to PostgreSQL"]
        gui.stage_index = -1
        gui.stopped = False
        gui.messages = queue.SimpleQueue()
        gui.elapsed = Mock()
        gui.progress = Mock()
        gui.stage_label = Mock()
        gui.status = Mock()
        gui.root = Mock()
        gui.log = Mock()
        for line in ("[01] DATA SPLITTING\n", "[02] MODEL PREDICTION\n",
                     "[03] MODEL EVALUATION\n", "[04] RESULTS\n",
                     "[05] SAVE TO POSTGRESQL\n"):
            gui.messages.put(line)
        gui.poll_output()
        self.assertEqual(gui.stage_index, 2)
        gui.progress.config.assert_called_with(value=2)
        self.assertEqual(gui.progress.config.call_count, 3)
