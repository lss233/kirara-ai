import pytest
from sqlalchemy import inspect
from sqlalchemy.engine import URL

from kirara_ai.database.manager import DatabaseManager
from kirara_ai.ioc.container import DependencyContainer


@pytest.mark.parametrize("database", ["in-memory", "percent-path"])
def test_migrations_use_the_application_database(tmp_path, monkeypatch, database):
    monkeypatch.chdir(tmp_path)
    db_file = tmp_path / "user data % 试用" / "kirara.db"
    db_file.parent.mkdir()
    db_url = URL.create(
        "sqlite", database=":memory:" if database == "in-memory" else str(db_file)
    )
    manager = DatabaseManager(DependencyContainer(), database_url=db_url)
    try:
        manager.initialize()
        assert "alembic_version" in inspect(manager.engine).get_table_names()
        if database == "percent-path":
            assert db_file.is_file()
    finally:
        manager.shutdown()
