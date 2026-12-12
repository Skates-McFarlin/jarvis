"""Replay the selected cross-workflow regression manifest."""

import argparse
import gc
import json
import unittest
from pathlib import Path

from tests.baseline import ROOT


class ReleaseResult(unittest.TextTestResult):
    def stopTest(self, test):
        super().stopTest(test)
        # Qt objects must be finalized on this thread before another fixture starts workers.
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "fixtures" / "workflow-regression.json").read_text(encoding="utf-8"))
    cases = {"tests." + test: family for family, tests in manifest.items() for test in tests}
    if len(cases) != sum(map(len, manifest.values())):
        raise ValueError("Duplicate workflow case.")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(cases)
    if loader.errors or suite.countTestCases() != len(cases):
        raise ValueError("The regression manifest must resolve each named test exactly once.")
    result = unittest.TextTestRunner(verbosity=2, resultclass=ReleaseResult).run(suite)
    problems = {test.id(): (status, detail) for status, group in (
        ("fail", result.failures), ("error", result.errors), ("skipped", result.skipped))
        for test, detail in group}
    report = [
        {"id": name, "family": family, "status": problems.get(name, ("pass", None))[0],
         "detail": problems.get(name, ("pass", None))[1]}
        for name, family in cases.items()
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
