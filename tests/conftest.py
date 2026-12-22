"""Shared helpers for the tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "web" / "engine.js"


def run_js(body: str, payload: object) -> object:
    """Run a snippet against the site's scoring engine."""
    script = (
        f"const E=require({json.dumps(str(ENGINE))});"
        "const d=JSON.parse(require('fs').readFileSync(0));"
        f"process.stdout.write(JSON.stringify((()=>{{{body}}})()))"
    )
    done = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)
