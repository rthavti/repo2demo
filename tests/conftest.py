import textwrap
from pathlib import Path

import pytest

README = """# Tasky

Tasky is a tiny task tracker with a REST API and a CLI. It stores tasks in SQLite.

## Features

- **Fast CLI** — add and list tasks from your terminal
- **REST API**: a small HTTP server exposing tasks as JSON
- Pluggable storage backends

## Installation

```bash
pip install -e .
```

## Usage

```bash
tasky add "write docs"
tasky list
```
"""

FILES = {
    "README.md": README,
    "pyproject.toml": """
        [project]
        name = "tasky"
        description = "A tiny task tracker"
        dependencies = ["flask>=3", "click"]
        [project.optional-dependencies]
        dev = ["pytest"]
        [project.scripts]
        tasky = "tasky.cli:main"
    """,
    "tasky/__init__.py": '"""Tasky package."""\n__version__ = "1.0"\n',
    "tasky/models.py": '''
        """Domain models for tasks."""
        from dataclasses import dataclass


        @dataclass
        class Task:
            """A single unit of work."""
            id: int
            title: str
            done: bool = False

            def complete(self) -> None:
                """Mark the task as done."""
                self.done = True
    ''',
    "tasky/store.py": '''
        """SQLite persistence for tasks."""
        import sqlite3
        from .models import Task


        class TaskStore:
            """Stores tasks in SQLite."""

            def __init__(self, path=":memory:"):
                self.db = sqlite3.connect(path)
                self.db.execute("create table if not exists t (id integer primary key, title text, done int)")

            def add(self, title: str) -> Task:
                """Insert a new task and return it."""
                cur = self.db.execute("insert into t (title, done) values (?, 0)", (title,))
                self.db.commit()
                return Task(cur.lastrowid, title)

            def list(self) -> list[Task]:
                """Return every task."""
                rows = self.db.execute("select id, title, done from t").fetchall()
                return [Task(r[0], r[1], bool(r[2])) for r in rows]
    ''',
    "tasky/cli.py": '''
        """Command line entry point."""
        import sys
        from tasky.store import TaskStore


        def main(argv=None):
            """Run the tasky CLI."""
            argv = argv or sys.argv[1:]
            store = TaskStore()
            if argv and argv[0] == "add":
                task = store.add(" ".join(argv[1:]))
                print(f"added {task.id}")
            for t in store.list():
                print(t.id, t.title, "x" if t.done else " ")
            return 0


        if __name__ == "__main__":
            main()
    ''',
    "web/server.js": '''
        // HTTP server exposing tasks as JSON
        const express = require('express');
        const { formatTask } = require('./format');

        class TaskServer {
          constructor(port) {
            this.port = port;
          }

          start() {
            const app = express();
            app.get('/tasks', (req, res) => res.json([]));
            return app.listen(this.port);
          }
        }

        function createServer(port = 3000) {
          return new TaskServer(port);
        }

        module.exports = { createServer, TaskServer };
    ''',
    "web/format.js": '''
        /** Format a task for display. */
        export const formatTask = (task) => `${task.id}: ${task.title}`;
    ''',
    "tests/test_store.py": '''
        from tasky.store import TaskStore


        def test_add():
            assert TaskStore().add("x").title == "x"
    ''',
}


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    root = tmp_path / "tasky"
    for rel, content in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(content).lstrip("\n"))
    return root
