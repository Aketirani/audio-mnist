import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock

from src.utilities.postgres import PostgresManager


class TestPostgresManager(unittest.TestCase):
    def setUp(self):
        self.manager = PostgresManager("postgres.yaml")
        self.connection = MagicMock()
        self.cursor = self.connection.cursor.return_value.__enter__.return_value
        self.manager._connect_to_database = Mock(return_value=self.connection)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.files = {}
        for table in ("prepared", "engineered", "predicted"):
            path = Path(folder.name) / f"{table}.csv"
            path.write_text("feature,gender\n1,0\n", encoding="utf-8", newline="\n")
            self.files[table] = path

    def test_replace_tables_uses_one_transaction(self):
        self.files["predicted"].write_bytes(b"feature,gender\r\n1,0\r\n")
        contents = []
        self.cursor.copy_expert.side_effect = lambda query, file: contents.append(file.read())
        self.manager.replace_tables(self.files, "gender")
        self.manager._connect_to_database.assert_called_once()
        self.assertEqual(self.cursor.execute.call_count, 6)
        self.assertEqual(contents, ["feature,gender\n1,0\n"] * 2 + ["feature,gender\r\n1,0\r\n"])
        self.connection.__exit__.assert_called_once_with(None, None, None)
        self.connection.close.assert_called_once()

    def test_upload_error_exits_transaction(self):
        self.cursor.copy_expert.side_effect = [None, RuntimeError("Upload failed")]
        with self.assertRaisesRegex(RuntimeError, "Upload failed"):
            self.manager.replace_tables(self.files, "gender")
        self.manager._connect_to_database.assert_called_once()
        self.assertIs(self.connection.__exit__.call_args.args[0], RuntimeError)
        self.assertEqual(self.cursor.copy_expert.call_count, 2)
        self.connection.close.assert_called_once()
