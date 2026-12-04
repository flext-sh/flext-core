"""Records the lazy namespace cost of the FlextUtilities parts in a fresh interpreter.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests import c, m, p, tm, u
from tests.benchmark import test_lazy_performance


class TestsFlextLazyNamespaceG3:
    """Records the namespace cost; it never fails on the numbers."""

    PROBE = """
import ast
import json
import re
import sys
import time
from pathlib import Path

import flext_core
from flext_core import lazy
from flext_core.flextlazy_namespace import FlextLazyNamespaceMeta
from flext_core.lazy import lazy_namespace

src = Path(flext_core.__file__).parent
facade = ast.parse((src / "utilities.py").read_text(encoding="utf-8"))
bases = [
    base.id
    for node in ast.walk(facade)
    if isinstance(node, ast.ClassDef) and node.name == "FlextUtilities"
    for base in node.bases
    if isinstance(base, ast.Name)
]
lazy_map = dict(
    re.findall(
        r'"(FlextUtilities\\w+)": "\\.(\\w+)"',
        (src / "_utilities" / "__init__.py").read_text(encoding="utf-8"),
    )
)
parts = [(f"flext_core._utilities.{lazy_map[name]}", name) for name in bases]


class Namespace(metaclass=FlextLazyNamespaceMeta):
    pass


lazy_namespace(Namespace, parts)
before = set(sys.modules)
start = time.process_time()
_ = Namespace._normalize_accessible_value
cpu = time.process_time() - start
imported = sorted(
    name
    for name in set(sys.modules) - before
    if name.startswith("flext_core._utilities.")
)
order = lazy.class_linearization(parts)
print(json.dumps({
    "accessed": "_normalize_accessible_value",
    "parts": len(parts),
    "utilities_imported": imported,
    "nodes_decoded": None if order is None else len(order),
    "fallback": order is None,
    "cpu_seconds": cpu,
}))
"""

    @staticmethod
    def _run(code: str, project_root: Path) -> dict[str, object]:
        output: p.Cli.CommandOutput = tm.ok(
            u.Cli.run_raw(
                [sys.executable, "-c", code],
                cwd=project_root,
                options=m.Cli.ProcessOptions(remove_env_keys=("PYTHONPATH",)),
            ),
        )
        tm.that(u.Cli.process_succeeded(output.outcome), eq=True, msg=output.stderr)
        return json.loads(output.stdout)

    @c.Tests.MARK.slow
    @c.Tests.MARK.benchmark
    def test_lazy_namespace_g3(self) -> None:
        """Record the cost of one member access on the FlextUtilities parts."""
        project_root = Path(__file__).resolve().parents[2]
        reports = project_root / ".reports"
        reports.mkdir(exist_ok=True)
        baseline_file = reports / "lazy-baseline.json"
        if not baseline_file.exists():
            self._baseline(project_root, baseline_file)
        baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
        record = self._run(self.PROBE, project_root)
        (reports / "lazy-namespace-g3.json").write_text(
            json.dumps({**record, "baseline": baseline}, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        tm.that(record["parts"], gt=0)

    def _baseline(self, project_root: Path, baseline_file: Path) -> None:
        probe = test_lazy_performance.TestsFlextLazyPerformance.PROBE
        baseline = self._run(probe, project_root)
        baseline_file.write_text(
            json.dumps(baseline, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
