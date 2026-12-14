"""Baseline of the lazy runtime counters, recorded from a fresh interpreter.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import flext_infra

from tests import m, p, tm, u


class TestsFlextLazyPerformance:
    """Records load-independent counters of the lazy runtime."""

    COUNTER_KEYS = ("standins", "parts_imported")
    OWNER_MODULE = "flext_core._utilities.text"
    PROBE = (
        "\n"
        "import json\n"
        "import sys\n"
        "\n"
        "import flext_core\n"
        "from flext_core.lazy import lazy\n"
        "\n"
        "def stats():\n"
        "    return {\n"
        '        "parts_imported": len(lazy.module_cache),\n'
        '        "standins": sum(owner is not sys.modules[name]\n'
        "                        for name, owner in lazy.module_cache.items()),\n"
        "    }\n"
        "\n"
        "\n"
        "before_modules = set(sys.modules)\n"
        'before = {"modules": len(before_modules), "stats": stats()}\n'
        'flext_core.u.normalize_alnum("Lazy Baseline")\n'
        'after = {"modules": len(sys.modules), "stats": stats()}\n'
        "imported = sorted(\n"
        "    name\n"
        "    for name in set(sys.modules) - before_modules\n"
        '    if name.startswith("flext_core._utilities.")\n'
        ")\n"
        "print(json.dumps({\n"
        '    "accessed": "u.normalize_alnum",\n'
        '    "before_access": before,\n'
        '    "after_access": after,\n'
        '    "utilities_imported": imported,\n'
        "}))\n"
    )

    @flext_infra.FlextInfraTestRunner.nodes.mark.slow
    @flext_infra.FlextInfraTestRunner.nodes.mark.benchmark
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
