"""Smoke test of tools/bench.py (issue #60): it runs, quick and on one small group."""

import json

import bench


def test_quick_benchmark_runs_and_writes_its_results(tmp_path, capsys):
    out = tmp_path / "bench.json"
    args = ["--quick", "--repeat", "1", "--groups", "sparse", "--json", str(out)]
    assert bench.main(args) == 0
    printed = capsys.readouterr().out
    assert "# package_commit: " in printed and "span 2**24" in printed
    results = json.loads(out.read_text())
    assert results["environment"]["mode"] == "quick"
    assert {r["group"] for r in results["results"]} == {"sparse"}
    assert all(len(r["seconds"]) == 1 for r in results["results"])
