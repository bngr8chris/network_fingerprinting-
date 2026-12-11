from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit


_SLUG_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def parse_kaggle_resource(value: str, resource_type: str = "dataset") -> tuple[str, str]:
    """Return a validated Kaggle resource kind and slug from a URL or slug."""
    source = value.strip()
    if not source:
        raise ValueError("Enter a Kaggle dataset or competition URL/slug.")

    if source.startswith(("https://", "http://")):
        parsed = urlsplit(source)
        hostname = (parsed.hostname or "").lower()
        if hostname != "kaggle.com" and not hostname.endswith(".kaggle.com"):
            raise ValueError("Only Kaggle URLs are supported.")
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        try:
            kind_index = parts.index("datasets")
            kind = "dataset"
            remaining = parts[kind_index + 1 :]
            if remaining and remaining[0] == "download":
                remaining = remaining[1:]
            slug_parts = remaining[:2]
        except ValueError:
            try:
                kind_index = parts.index("competitions")
            except ValueError as exc:
                raise ValueError(
                    "Kaggle URL must identify a dataset or competition."
                ) from exc
            kind = "competition"
            remaining = parts[kind_index + 1 :]
            if remaining and remaining[0] in {"data", "download"}:
                slug_parts = remaining[-1:]
            else:
                slug_parts = remaining[:1]
    else:
        kind = resource_type.strip().lower()
        if kind not in {"dataset", "competition"}:
            raise ValueError("Choose Kaggle resource type Dataset or Competition.")
        slug_parts = [part for part in source.strip("/").split("/") if part]

    expected_parts = 2 if kind == "dataset" else 1
    if len(slug_parts) != expected_parts or not all(
        _SLUG_PART.fullmatch(part) for part in slug_parts
    ):
        expected = "owner/dataset" if kind == "dataset" else "competition-name"
        raise ValueError(f"Expected a Kaggle {kind} slug in the form {expected}.")
    return kind, "/".join(slug_parts)
