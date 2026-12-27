"""The README's runnable examples must actually run."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
BLOCKS = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S)
# Illustrative snippets with undefined names (ms1/ms2 placeholders, a method signature)
RUNNABLE = [b for b in BLOCKS if "def logits" not in b and "annotate(ms1, ms2" not in b]


def test_readme_has_examples():
    assert len(RUNNABLE) >= 2


@pytest.mark.parametrize("code", RUNNABLE, ids=lambda c: c.strip().splitlines()[0][:40])
def test_readme_example_runs(code, monkeypatch):
    monkeypatch.chdir(ROOT)   # examples use repo-relative paths
    exec(compile(code, "README.md", "exec"), {})
