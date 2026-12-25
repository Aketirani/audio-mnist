import json
import os
from functools import cached_property

import yaml


class Setup:
    """Read configuration and resolve repository paths."""

    def __init__(self, cfg_file: str) -> None:
        self.cfg_file = cfg_file
        self.root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    @cached_property
    def config(self) -> dict:
        return self.read_file(os.path.join(self.root, "config"), self.cfg_file)

    def read_config(self) -> dict:
        return self.config

    @staticmethod
    def read_file(filepath: str, filename: str) -> dict:
        """Read a YAML file."""
        overrides = json.loads(os.environ.get("AUDIOMNIST_PARAMETERS", "{}"))
        key = "config" if filename == "config.yaml" and os.path.basename(filepath) == "config" else filename
        if key in overrides:
            return overrides[key]
        with open(os.path.join(filepath, filename), encoding="utf-8") as file:
            return yaml.safe_load(file)

    @staticmethod
    def extract_file_info(filepath: str) -> tuple:
        """Extract digit, speaker and repetition from the filename."""
        return tuple(os.path.splitext(os.path.basename(filepath))[0].split("_"))

    def _path(self, folder: str) -> str:
        return os.path.abspath(os.path.join(self.root, self.config["project"], folder))

    def set_audio_path(self) -> str:
        return self._path("audio")

    def set_data_path(self) -> str:
        return self._path("data")

    def set_img_path(self) -> str:
        return self._path("assets")

    def set_param_path(self) -> str:
        return self._path("parameters")

    def set_plot_path(self) -> str:
        return self._path("plots")

    def set_html_path(self) -> str:
        return self._path("html")

    def set_result_path(self) -> str:
        return self._path("results")

    def set_test_path(self) -> str:
        return self._path("tests")

    def set_txt_path(self) -> str:
        return self._path("text")

    def set_model_path(self) -> str:
        return self.set_param_path()

    @staticmethod
    def loop_progress(index: int, total: int, show_every: int = 1):
        """Print progress at the specified interval."""
        if index % show_every == 0 or index == total:
            print(f"Progress: {index / total:.2%}")
