"""Baseline of the lazy runtime counters, recorded from a fresh interpreter.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests import c, m, p, tm, u


class TestsFlextLazyPerformance:
    """Records load-independent counters of the lazy runtime."""

    COUNTER_KEYS = ("module_cache", "standins", "parts_imported")
    OWNER_MODULE = "flext_core._utilities.text"
    PROBE = """
import json
import sys

import flext_core
from flext_core import lazy, u

def stats():
    return {**lazy.cache_stats, **lazy.discovery_stats}


before_modules = set(sys.modules)
before = {"modules": len(before_modules), "stats": stats()}
u.normalize_alnum("Lazy Baseline")
after = {"modules": len(sys.modules), "stats": stats()}
imported = sorted(
    name
    for name in set(sys.modules) - before_modules
    if name.startswith("flext_core._utilities.")
)
print(json.dumps({
    "accessed": "u.normalize_alnum",
    "before_access": before,
    "after_access": after,
    "utilities_imported": imported,
}))
"""

    @c.Tests.MARK.slow
    @c.Tests.MARK.benchmark
    def test_lazy_counters_baseline(self) -> None:
        """Record the lazy counters before and after one utility access."""
        project_root = Path(__file__).resolve().parents[2]
        output: p.Cli.CommandOutput = tm.ok(
            u.Cli.run(
                [sys.executable, "-c", self.PROBE],
                m.Cli.RunRequest(
                    check=False,
                    cwd=project_root,
                    **dict(m.Cli.ProcessOptions(remove_env_keys=("PYTHONPATH",))),
                ),
                m.Cli.RunRequest.model_validate({
                    **dict(
                        m.Cli.ProcessOptions.model_validate(
                            m.Cli.ProcessOptions(remove_env_keys=("PYTHONPATH",)),
                            from_attributes=True,
                        )
                    ),
                    "cwd": project_root,
                    "check": False,
                }),
            ),
        )
        tm.that(u.Cli.process_succeeded(output.outcome), eq=True, msg=output.stderr)
        baseline = json.loads(output.stdout)

        reports = project_root / ".reports"
        reports.mkdir(exist_ok=True)
        (reports / "lazy-baseline.json").write_text(
            json.dumps(baseline, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        before = baseline["before_access"]
        after = baseline["after_access"]
        tm.that(before["modules"], gt=0)
        tm.that(after["modules"], gte=before["modules"])
        for key in self.COUNTER_KEYS:
            tm.that(before["stats"][key], gte=0)
            tm.that(after["stats"][key], gte=before["stats"][key])
        tm.that(baseline["utilities_imported"], has=self.OWNER_MODULE)
        # The runtime publishes no stand-in, before or after an access.
        tm.that(before["stats"]["standins"], eq=0)
        tm.that(after["stats"]["standins"], eq=0)
