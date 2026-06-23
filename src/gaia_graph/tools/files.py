"""File parsing tools with a small workspace boundary."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from gaia_graph.attachments import ParsedFile


def read_text_file(path: str, workspace: str | None = None, max_chars: int = 4000) -> ParsedFile:
    """Read a UTF-8 text file inside the allowed workspace/examples boundary."""

    resolved = _resolve_allowed_path(path, workspace)
    content = resolved.read_text(encoding="utf-8")[:max_chars]
    return ParsedFile(
        path=str(resolved),
        file_type="txt",
        summary=f"Text file with {len(content)} characters",
        content=content,
    )


def read_csv_file(path: str, workspace: str | None = None) -> ParsedFile:
    """Read a CSV file and summarize its shape."""

    resolved = _resolve_allowed_path(path, workspace)
    with resolved.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))

    row_count = max(len(rows) - 1, 0) if rows else 0
    column_count = len(rows[0]) if rows else 0
    preview = _preview_rows(rows)
    return ParsedFile(
        path=str(resolved),
        file_type="csv",
        summary=f"CSV file with {row_count} data row(s) and {column_count} column(s)",
        content=preview,
        rows=row_count,
        columns=column_count,
    )


def summarize_table(rows: int, columns: int) -> str:
    """Return a small table summary."""

    return f"Table with {rows} data row(s) and {columns} column(s)"


def pdf_extract_text(path: str, workspace: str | None = None) -> ParsedFile:
    """Placeholder PDF parser until a real PDF dependency is added."""

    resolved = _resolve_allowed_path(path, workspace)
    return ParsedFile(
        path=str(resolved),
        file_type="pdf",
        summary="PDF text extraction is not implemented yet",
    )


def parsed_file_to_data(parsed: ParsedFile) -> dict[str, Any]:
    """Convert ParsedFile to plain data for ToolResult storage."""

    return {
        "path": parsed.path,
        "file_type": parsed.file_type,
        "summary": parsed.summary,
        "content": parsed.content,
        "rows": parsed.rows,
        "columns": parsed.columns,
    }


def _resolve_allowed_path(path: str, workspace: str | None = None) -> Path:
    root = (Path(workspace) if workspace else _project_root()).absolute()
    requested = Path(path).expanduser()
    if not requested.is_absolute():
        requested = root / requested
    resolved = requested.absolute()

    examples = root / "examples"
    if not (_is_relative_to(resolved, root) or _is_relative_to(resolved, examples)):
        raise ValueError("file path is outside the allowed workspace")
    if not resolved.is_file():
        raise ValueError(f"file does not exist: {path}")
    return resolved


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
    except ValueError:
        return False
    return True


def _project_root() -> Path:
    return Path(__file__).absolute().parents[3]


def _preview_rows(rows: list[list[str]], limit: int = 3) -> str:
    return "\n".join(",".join(row) for row in rows[:limit])
