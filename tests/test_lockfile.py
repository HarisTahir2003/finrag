"""requirements.lock is what the deployed image installs, hash for hash.

A dependency added to pyproject.toml without re-locking would be missing from
the image and fail at import on Cloud Run, after every local test had passed.
"""

import re
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
# The extras the Dockerfile's lock is compiled with; its header names them.
IMAGE_EXTRAS = ("local", "api", "app", "groq", "vertex")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _locked() -> dict[str, str]:
    text = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    return {_norm(n): v for n, v in re.findall(r"^([A-Za-z0-9_.\-]+)==(\S+)", text, re.MULTILINE)}


def test_every_dependency_the_image_needs_is_locked():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    wanted = list(project["dependencies"])
    for extra in IMAGE_EXTRAS:
        wanted += project["optional-dependencies"][extra]
    names = {_norm(re.match(r"[A-Za-z0-9_.\-]+", req).group()) for req in wanted}
    missing = sorted(names - set(_locked()))
    assert not missing, f"re-lock: {missing} are in pyproject.toml but not requirements.lock"


def test_the_lock_names_the_extras_the_test_checks():
    header = (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()[1]
    assert all(f"--extra {e}" in header for e in IMAGE_EXTRAS), header


def test_torch_is_the_cpu_build_and_nothing_pulls_cuda():
    locked = _locked()
    assert locked["torch"].endswith("+cpu"), locked["torch"]
    assert not [n for n in locked if n.startswith("nvidia-") or n == "triton"]
