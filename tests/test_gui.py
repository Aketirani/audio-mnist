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
