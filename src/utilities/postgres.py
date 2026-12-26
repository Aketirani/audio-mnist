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

    def _execute_query(self, query) -> None:
        with closing(self._connect_to_database()) as conn, conn, conn.cursor() as cur:
            cur.execute(query)

    def write_csv_to_table(self, file_path: str, table_name: str) -> None:
        query = sql.SQL("COPY {} FROM STDIN WITH CSV HEADER").format(
            sql.Identifier(table_name)
        )
        with closing(self._connect_to_database()) as conn, conn, conn.cursor() as cur:
            with open(file_path, encoding="utf-8") as file:
                cur.copy_expert(query, file)

    def create_table_from_csv(
        self, file_path: str, table_name: str, target_column: str = None
    ) -> None:
        with open(file_path, encoding="utf-8") as file:
            columns = next(csv.reader(file))
        definitions = [
            sql.SQL("{} {}").format(
                sql.Identifier(column),
                sql.SQL("VARCHAR(10)" if column == target_column else "NUMERIC"),
            )
            for column in columns
        ]
        query = sql.SQL("CREATE TABLE {} ({})").format(
            sql.Identifier(table_name), sql.SQL(", ").join(definitions)
        )
        self._execute_query(query)

    def drop_table(self, table_name: str) -> None:
        self._execute_query(
            sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(table_name))
        )
