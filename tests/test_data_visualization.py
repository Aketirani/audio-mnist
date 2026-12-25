import os
import tempfile
from PIL import Image
import unittest

import numpy as np
import pandas as pd

from src.data_visualization import DataVisualization


class TestDataVisualization(unittest.TestCase):
    """
    Test class for the DataVisualization class
    """

    def setUp(self):
        """
        Set up the class with test fixtures

        :param setup: class, create an instance of the Setup class
        :param data_visualization: class, create an instance of the DataVisualization class
        :param data: np.ndarray, data array
        :param columns: np.ndarray, column names
        :param plot_name: str, plot name
        :param matrix: pd.DataFrame, data matrix
        """
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.data_visualization = DataVisualization(
            plot_path=self.folder, html_path=None
        )
        self.data = np.array([0.1, 0.2, 0.3, 0.4])
        self.columns = ["col1", "col2", "col3", "col4"]
        self.plot_name = "test_plot.png"
        self.matrix = pd.DataFrame(
            [self.data, self.data, self.data, self.data], columns=self.columns
        )

    def test_plot_column_dist(self):
        self.data_visualization.plot_column_dist(
            self.matrix, self.plot_name, target_column="col1"
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.folder, self.plot_name))
        )
        with Image.open(os.path.join(self.folder, self.plot_name)) as image:
            image.verify()

    def test_plot_column_box(self):
        self.data_visualization.plot_column_box(
            self.matrix, self.plot_name, target_column="col1"
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.folder, self.plot_name))
        )
        with Image.open(os.path.join(self.folder, self.plot_name)) as image:
            image.verify()

    def test_plot_corr_matrix(self):
        self.data_visualization.plot_corr_matrix(self.matrix, self.plot_name)
        self.assertTrue(
            os.path.exists(os.path.join(self.folder, self.plot_name))
        )
        with Image.open(os.path.join(self.folder, self.plot_name)) as image:
            image.verify()

    def test_plot_loss(self):
        self.data_visualization.plot_loss(
            self.data, self.data, self.data, self.plot_name
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.folder, self.plot_name))
        )
        with Image.open(os.path.join(self.folder, self.plot_name)) as image:
            image.verify()

    def test_plot_accuracy(self):
        self.data_visualization.plot_accuracy(
            self.data, self.data, self.data, self.plot_name
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.folder, self.plot_name))
        )
        with Image.open(os.path.join(self.folder, self.plot_name)) as image:
            image.verify()
