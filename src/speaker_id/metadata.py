"""Small public metadata tables used for gender stratification and name overlap."""

from __future__ import annotations

from pathlib import Path


def _split_line(line: str) -> list[str]:
    if "\t" in line:
        return [part.strip() for part in line.split("\t")]
    if "," in line:
        return [part.strip() for part in line.split(",")]
    return line.split()


def read_meta_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    if not lines:
        return []
    header_parts = [part.lower() for part in _split_line(lines[0])]
    has_header = any("id" in part or "gender" in part or "name" in part for part in header_parts)
    rows = []
    data_lines = lines[1:] if has_header else lines
    keys = header_parts if has_header else []
    for line in data_lines:
        parts = _split_line(line)
        if keys and len(parts) == len(keys):
            rows.append(dict(zip(keys, parts)))
        else:
            rows.append({f"col_{index}": value for index, value in enumerate(parts)})
    return rows


def _speaker_id(row: dict[str, str]) -> str:
    for key, value in row.items():
        if "id" in key and value.startswith("id") and value[2:].isdigit():
            return value
    for value in row.values():
        if value.startswith("id") and value[2:].isdigit():
            return value
    return ""


def _gender(row: dict[str, str]) -> str:
    for key, value in row.items():
        if "gender" in key:
            token = value.strip().lower()
            if token.startswith("m"):
                return "m"
            if token.startswith("f"):
                return "f"
    for value in row.values():
        token = value.strip().lower()
        if token in {"m", "f", "male", "female"}:
            return token[0]
    return ""


def _name(row: dict[str, str]) -> str:
    for key, value in row.items():
        if any(token in key for token in ("vgg", "name", "speaker")) and not value.startswith("id"):
            return value
    values = list(row.values())
    if len(values) >= 2 and not values[1].startswith("id"):
        return values[1]
    return ""


def _split_name(row: dict[str, str]) -> str:
    for key, value in row.items():
        if key in {"set", "split"} or key.endswith(" set"):
            return value.strip().lower()
    return ""


def normalize_name(name: str) -> str:
    return " ".join(name.replace("_", " ").replace(".", " ").lower().split())


def load_speaker_table(path: Path) -> list[dict[str, str]]:
    records = []
    for row in read_meta_rows(path):
        speaker_id = _speaker_id(row)
        if not speaker_id:
            continue
        records.append(
            {
                "speaker_id": speaker_id,
                "name": _name(row),
                "normalized_name": normalize_name(_name(row)),
                "gender": _gender(row),
                "split": _split_name(row),
            }
        )
    return records


def gender_map(path: Path) -> dict[str, str]:
    return {row["speaker_id"]: row["gender"] for row in load_speaker_table(path) if row["gender"]}
