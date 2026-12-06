"""Enforce AGENTS.md rule: isolate heavy local AI ML dependencies from root GUI venv."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

FORBIDDEN_ROOT_PACKAGES = frozenset(
    {
        "torch",
        "torchaudio",
        "torchvision",
        "fairseq",
        "rvc",
        "rvc-python",
        "tts",
        "coqui-tts",
        "f5-tts",
        "faster-whisper",
        "ctranslate2",
        "transformers",
    }
)


def _extract_package_name(requirement: str) -> str:
    match = re.match(r"^\s*([A-Za-z0-9_.-]+)", requirement)
    return match.group(1).lower().replace("_", "-") if match else ""


def test_root_pyproject_excludes_heavy_ml_packages() -> None:
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    all_reqs: list[str] = list(data.get("project", {}).get("dependencies", []))
    for group_reqs in data.get("dependency-groups", {}).values():
        all_reqs.extend(group_reqs)

    installed_names = {_extract_package_name(req) for req in all_reqs}
    violations = installed_names & FORBIDDEN_ROOT_PACKAGES
    assert not violations, (
        f"Forbidden heavy ML packages found in root pyproject.toml: {sorted(violations)}. "
        "Move them into isolated workers/<name>/pyproject.toml."
    )

