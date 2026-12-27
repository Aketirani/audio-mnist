import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from src.utilities.execution_log import ExecutionLog, duration, log_progress


class TestExecutionLog(unittest.TestCase):
    def test_progress_milestones(self):
        for total, interval in ((180, 20), (60, 10), (7, 20)):
            with self.subTest(total=total), redirect_stdout(io.StringIO()) as output:
                for completed in range(1, total + 1):
                    log_progress(completed, total, interval)
                lines = output.getvalue().splitlines()
                self.assertEqual(len(lines), 100 // interval)
                self.assertTrue(lines[-1].endswith(f"100% ({total}/{total})"))

    def test_duration_and_summary(self):
        with patch("src.utilities.execution_log.perf_counter", side_effect=[0, 1, 4, 4, 9, 10]):
            with redirect_stdout(io.StringIO()) as output:
                log = ExecutionLog()
                with log.section("Data Preparation"):
                    pass
                with log.section("Model Training"):
                    pass
                log.summary("Completed")
        result = output.getvalue()
        self.assertIn("[01] DATA PREPARATION", result)
        self.assertIn("[02] MODEL TRAINING", result)
        self.assertIn("Data Preparation        : 00:00:03", result)
        self.assertIn("Model Training          : 00:00:05", result)
        self.assertIn("Total execution time    : 00:00:10", result)
        self.assertEqual(duration(3661), "01:01:01")

    def test_failed_section_records_elapsed_time(self):
        with redirect_stdout(io.StringIO()):
            log = ExecutionLog()
            with self.assertRaises(RuntimeError), log.section("Model Training"):
                raise RuntimeError("Training failed")
            log.summary("Failed")
        self.assertEqual(log.sections[0][0], "Model Training")
