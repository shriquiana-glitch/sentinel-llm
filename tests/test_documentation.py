"""Offline checks for the links and measured claims in the project overview."""

import json
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_markdown_destinations_and_guide_coverage() -> None:
    guides = set((ROOT / "docs").glob("*.md"))
    referenced = set[Path]()
    for document in [ROOT / "README.md", *guides]:
        text = document.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            url = urlsplit(link)
            if url.scheme:
                continue
            target = (document.parent / unquote(url.path)).resolve() if url.path else document
            assert target.is_relative_to(ROOT) and target.is_file(), (document, link)
            if document.name == "README.md":
                referenced.add(target)
            if url.fragment:
                headers = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE)
                assert url.fragment in {
                    re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headers
                }
    assert guides <= referenced
    assert ROOT / "LICENSE" in referenced


def test_readme_benchmark_tables_match_measured_distributions() -> None:
    rows = [line.replace("*", "") for line in README.splitlines() if line.startswith("|")]
    for name in ("benchmark-windows.json", "benchmark-100ms.json"):
        report = json.loads((ROOT / "docs" / name).read_text(encoding="utf-8"))
        comparison = report["comparison"]
        first = next(
            i
            for i, row in enumerate(rows)
            if (f"{report['plan']['delay_ms']:g} ms · {report['plan']['pairs']} trials" in row)
        )
        for offset, path in enumerate(("direct", "bypass", "hit", "paired_overhead_ms")):
            timing = comparison[path]
            if path != "paired_overhead_ms":
                timing = timing["ms"]
            assert rows[first + offset].endswith(
                " | ".join(f"{timing[p]:.3f}" for p in ("p50", "p95", "p99")) + " |"
            )
        change = comparison["hit"]["ms"]["p50"] / comparison["bypass"]["ms"]["p50"] - 1
        direction = "slower" if change > 0 else "faster"
        assert f"{abs(change):.1%} {direction}" in README
        if name == "benchmark-windows.json":
            mixed = report["mixed"]
            assert f"{mixed['saved_fraction']:.2%}" in README
            assert f"{mixed['n']:,} requests" in README
            assert f"{mixed['rps']:.2f} RPS" in README


def test_optimized_comparison_matches_both_reports() -> None:
    old, new = [
        json.loads((ROOT / "docs" / f"benchmark-{run}.json").read_text(encoding="utf-8"))
        for run in ("windows", "phase9")
    ]

    def cell(data: dict[str, float]) -> str:
        return " / ".join(f"{data[key]:.3f}" for key in ("p50", "p95", "p99"))

    for key in ("direct", "bypass", "hit", "exact_hit", "cold_hit", "paired_overhead_ms"):
        values = []
        for report in (old, new):
            entry = report["comparison"].get(key)
            values.append(cell(entry.get("ms", entry)) if entry else "Unmeasured")
        assert "| " + " | ".join(values) + " |" in README
    assert f"{new['mixed']['rps']:.2f} RPS" in README
    assert new["resources"]["idle"]["active"] == 0


def test_license_and_distribution_metadata() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["readme"] == "README.md"
    assert project["license"] == "MIT"
    assert "LICENSE" in project["license-files"]
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License\n")


def test_concurrent_phase_comparison_matches_both_reports() -> None:
    for phase in (9, 10):
        path = ROOT / "docs" / f"benchmark-phase{phase}.json"
        result = json.loads(path.read_text(encoding="utf-8"))["mixed"]
        timing = " | ".join(f"{result['ms'][p]:.3f}" for p in ("p50", "p95", "p99"))
        row = (
            f"| {phase} | {result['n']:,} | {result['counts']['attack']:,} | "
            f"{timing} | {result['rps']:.2f} RPS |"
        )
        assert row in README
