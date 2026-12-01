"""The secret scan catches a planted credential and passes clean files (NFR-07).

The fake tokens are built at run time, so this file holds nothing that looks
like a credential and the repository's own scan stays clean.
"""

import os
import random
import shutil
import string
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCAN = REPO / "scripts" / "secret_scan.sh"


def scanner_available() -> bool:
    return (
        bool(os.environ.get("GITLEAKS"))
        or shutil.which("gitleaks") is not None
        or (REPO / ".cache" / "bin" / "gitleaks").is_file()
        or shutil.which("go") is not None
    )


@pytest.fixture(autouse=True)
def require_scanner() -> None:
    """Skip without a scanner, except in CI, where a missing scanner is a failure."""
    if scanner_available():
        return
    if os.environ.get("ENOS_REQUIRE_SECRET_SCAN") == "1":
        pytest.fail("gitleaks is required here but neither it nor Go is installed")
    pytest.skip("gitleaks is not installed and Go is not available to build it")


def scan_command() -> list[str]:
    """How to start the scan script on this platform.

    Linux and macOS execute the script itself. Windows cannot, so there it is
    handed to the bash that ships with Git for Windows. The ``bash`` on a
    Windows PATH is not used, because it can be the WSL launcher.
    """
    if os.name != "nt":
        return [str(SCAN)]
    git = shutil.which("git")
    # git.exe sits in <Git>/cmd or <Git>/<toolchain>/bin; bash is <Git>/bin/bash.exe.
    for folder in list(Path(git).resolve().parents)[:3] if git else []:
        bash = folder / "bin" / "bash.exe"
        if bash.is_file():
            return [str(bash), str(SCAN)]
    if os.environ.get("ENOS_REQUIRE_SECRET_SCAN") == "1":
        pytest.fail("the bash of Git for Windows is required to run the scan script")
    pytest.skip("the bash of Git for Windows was not found, so the scan script cannot run")


def scan_directory(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*scan_command(), "--dir", str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )


def fake_token(prefix: str, alphabet: str, length: int) -> str:
    rng = random.Random(7)
    return prefix + "".join(rng.choices(alphabet, k=length))


@pytest.mark.parametrize(
    ("filename", "token"),
    [
        ("notebook_output.txt", fake_token("hf_", string.ascii_letters, 34)),
        ("settings.py", fake_token("ghp_", string.ascii_letters + string.digits, 36)),
    ],
    ids=["hugging-face-token", "github-token"],
)
def test_scan_fails_on_a_planted_token(tmp_path: Path, filename: str, token: str) -> None:
    (tmp_path / filename).write_text(f"token = '{token}'\n")
    result = scan_directory(tmp_path)
    assert result.returncode == 1, result.stderr
    # The finding is reported redacted: the token itself must not be echoed.
    assert token not in result.stdout + result.stderr


def test_scan_passes_clean_files(tmp_path: Path) -> None:
    (tmp_path / "labels.py").write_text("account_label = 'member-a'\n")
    result = scan_directory(tmp_path)
    assert result.returncode == 0, result.stderr


def test_scan_of_the_repository_history_is_clean() -> None:
    result = subprocess.run(
        scan_command(), capture_output=True, text=True, check=False, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr
