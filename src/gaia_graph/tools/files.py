"""File parsing tools with a small workspace boundary."""

from __future__ import annotations

import csv
import re
import zlib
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
    """Extract lightweight text from simple PDFs without adding a dependency."""

    resolved = _resolve_allowed_path(path, workspace)
    content = _extract_pdf_text_from_bytes(resolved.read_bytes())
    if not content:
        return ParsedFile(
            path=str(resolved),
            file_type="pdf",
            summary="PDF text extraction found no readable text",
        )
    return ParsedFile(
        path=str(resolved),
        file_type="pdf",
        summary=f"PDF file with {len(content)} extracted characters",
        content=content,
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


def _preview_rows(rows: list[list[str]], limit: int = 25) -> str:
    return "\n".join(",".join(row) for row in rows[:limit])


def _extract_pdf_text_from_bytes(data: bytes, max_chars: int = 4000) -> str:
    chunks: list[bytes] = []
    chunks.extend(match.group(1) for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL))

    decoded_parts: list[str] = []
    for chunk in chunks:
        decoded_parts.append(_decode_pdf_stream_text(chunk))
        try:
            decoded_parts.append(_decode_pdf_stream_text(zlib.decompress(chunk)))
        except zlib.error:
            pass

    if not decoded_parts:
        decoded_parts.append(_decode_pdf_stream_text(data))
    text = " ".join(part for part in decoded_parts if part)
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def _decode_pdf_stream_text(data: bytes) -> str:
    text = data.decode("latin-1", errors="ignore")
    literal_strings = [_unescape_pdf_string(match.group(1)) for match in re.finditer(r"\((.*?)\)", text, re.DOTALL)]
    hex_strings = [
        bytes.fromhex(re.sub(r"\s+", "", match.group(1))).decode("latin-1", errors="ignore")
        for match in re.finditer(r"<([0-9A-Fa-f\s]{4,})>", text)
        if len(re.sub(r"\s+", "", match.group(1))) % 2 == 0
    ]
    return " ".join(item for item in literal_strings + hex_strings if _looks_like_text(item))


def _unescape_pdf_string(value: str) -> str:
    value = value.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
    value = value.replace(r"\n", " ").replace(r"\r", " ").replace(r"\t", " ")
    return value


def _looks_like_text(value: str) -> bool:
    cleaned = value.strip()
    if len(cleaned) < 2:
        return False
    printable = sum(1 for char in cleaned if char.isprintable())
    return printable / len(cleaned) >= 0.8 and any(char.isalpha() for char in cleaned)
