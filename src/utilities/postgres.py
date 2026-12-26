import csv
from contextlib import closing

import psycopg2
from psycopg2 import sql

from src.utilities.setup import Setup


class PostgresManager:
    """Manage PostgreSQL connections and CSV uploads."""

    def __init__(self, pgs_file: str) -> None:
        self.setup = Setup(pgs_file)

    def read_config(self) -> dict:
        return self.setup.read_config()

    def _connect_to_database(self):
        return psycopg2.connect(**self.read_config()["connection"])

    def replace_tables(self, files: dict, target_column: str) -> None:
        """Replace all configured tables in a single transaction."""
        with closing(self._connect_to_database()) as conn, conn, conn.cursor() as cur:
            for table, file_path in files.items():
                with open(file_path, encoding="utf-8", newline="") as file:
                    columns = next(csv.reader(file))
                    definitions = [
                        sql.SQL("{} {}").format(
                            sql.Identifier(column),
                            sql.SQL("VARCHAR(10)" if column == target_column else "NUMERIC"),
                        )
                        for column in columns
                    ]
                    cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(table)))
                    cur.execute(
                        sql.SQL("CREATE TABLE {} ({})").format(
                            sql.Identifier(table), sql.SQL(", ").join(definitions)
                        )
                    )
                    file.seek(0)
                    query = sql.SQL("COPY {} FROM STDIN WITH CSV HEADER").format(
                        sql.Identifier(table)
                    )
                    cur.copy_expert(query, file)
