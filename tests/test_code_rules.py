"""The shared MorphoBricks code standards (design v0.4 §9): the file, its baseline, the layers.

``tools/gates/code_rules.py`` is MorphoBricks-Spec's, vendored with the ADR 0014 gates
(``tools/gates.PIN``, checked by ``tests/test_gates_pin.py``; the Spec tests each rule);
``tools/check.py`` runs it with Ruff (``--ignore-noqa``) against a baseline that may only shrink.
normalization adopted the rules with its findings at v0.3.3 in that baseline; new and moved code
complies.
"""

from __future__ import annotations

import json

import pytest

import check
from code_rules import RATCHETED_NOQA, compare_with_baseline, shrunk_baseline


@pytest.fixture(scope="module")
def current():
    return check.all_problems()


def _baseline():
    return json.loads((check.ROOT / check.config()["baseline"]).read_text(encoding="utf-8"))


def test_the_repository_matches_its_baseline(current):
    """No new violation, none grown, and the baseline as small as the code allows."""
    problems, noqa = current
    baseline = _baseline()
    assert compare_with_baseline(problems, noqa, baseline) == []
    assert shrunk_baseline(problems, noqa, baseline) == baseline


def test_no_ratcheted_noqa():
    assert _baseline()["noqa"] == dict.fromkeys(RATCHETED_NOQA, 0)


def test_a_new_violation_breaks_the_baseline(current):
    problems, noqa = current
    extra = "src/morphobricks_normalization/rgb.py f: 1 Ruff findings any-type"
    assert compare_with_baseline([*problems, extra], noqa, _baseline())


def test_every_package_module_has_a_layer():
    package = check.ROOT / check.config()["package"]
    modules = {check._module_name(path, package) for path in package.rglob("*.py")}
    assert modules == set(check.config()["layers"])
