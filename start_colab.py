#!/usr/bin/env python3
"""Minimal Google Colab launcher for the Qwen4 Strata notebook.

Edit the config values below (or pass CLI flags) before running without --dry-run.
Notes:
- ngrok setup already lives inside the notebook; this script does not manage secrets or tunnels.
- Colab CLI 0.8.1 runs local Python scripts (not a Google Drive URL directly).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# User config — fill in placeholders before running live
# ---------------------------------------------------------------------------
COLAB_CLI = r"C:\Users\nghoa\.local\bin\colab.exe"

# Reference only: Colab CLI 0.8.1 cannot open a Google Drive URL directly.
NOTEBOOK_URL = "https://colab.research.google.com/drive/1-N3uVq3BTPIqrSY5LSRMpOQzoov97wqa?authuser=1"
COLAB_SESSION = "qwen4-strata"
# Optional: only needed for `run` / `exec`. For normal use, start the session and
# run the notebook cells in the browser.
COLAB_SCRIPT: str | None = None

# Colab GPU tiers — uncomment one (None = CPU default when TPU is also None).
# GOTCHA: colab CLI silently falls back to A100 on an unrecognized --gpu value.
# COLAB_GPU: str | None = None  # CPU default
COLAB_GPU = "T4"
# COLAB_GPU = "L4"
# COLAB_GPU = "G4"
# COLAB_GPU = "H100"
# COLAB_GPU = "A100"

# Colab TPU tiers — uncomment one instead of COLAB_GPU (mutually exclusive).
COLAB_TPU: str | None = None
# COLAB_TPU = "V5E1"
# COLAB_TPU = "V6E1"

# Colab Pro/Pro+ only; ignored on L4, V5E1, and V6E1.
COLAB_HIGH_MEM = False

# ---------------------------------------------------------------------------
# Guardrail constants
# ---------------------------------------------------------------------------
VALID_GPUS = ("T4", "L4", "G4", "H100", "A100")
VALID_TPUS = ("V5E1", "V6E1")


def _require_filled(name: str, value: str | None) -> str:
    if not value or "<" in value or ">" in value:
        raise ValueError(f"{name} is still a placeholder or empty: {value!r}")
    return value


def build_command(args: argparse.Namespace) -> list[str]:
    gpu = args.gpu.upper() if args.gpu else None
    tpu = args.tpu.upper() if args.tpu else None
    if gpu and tpu:
        raise ValueError("Use only one of --gpu or --tpu, not both.")
    if gpu and gpu not in VALID_GPUS:
        raise ValueError(
            f"Invalid --gpu {args.gpu!r}. Valid: {', '.join(VALID_GPUS)} "
            "(colab CLI silently falls back to A100 on invalid names)."
        )
    if tpu and tpu not in VALID_TPUS:
        raise ValueError(f"Invalid --tpu {args.tpu!r}. Valid: {', '.join(VALID_TPUS)}.")
    if args.high_mem and (gpu == "L4" or tpu):
        print("warning: --high-mem is ignored by Colab for L4 and TPU accelerators.", file=sys.stderr)

    cmd = [COLAB_CLI]
    if args.action == "sessions":
        return cmd + ["sessions"]

    session = _require_filled("COLAB_SESSION", args.session)
    if args.action == "start":
        cmd += ["new", "-s", session]
        if gpu:
            cmd += ["--gpu", gpu]
        elif tpu:
            cmd += ["--tpu", tpu]
        if args.high_mem:
            cmd.append("--high-mem")
        return cmd
    if args.action == "run":
        script = _require_filled("COLAB_SCRIPT", args.script)
        if not args.dry_run and not Path(script).is_file():
            raise ValueError(f"COLAB_SCRIPT does not exist: {script}")
        cmd += ["run", "-s", session]
        if gpu:
            cmd += ["--gpu", gpu]
        elif tpu:
            cmd += ["--tpu", tpu]
        if args.high_mem:
            cmd.append("--high-mem")
        return cmd + [script]
    if args.action == "exec":
        script = _require_filled("COLAB_SCRIPT", args.script)
        if not args.dry_run and not Path(script).is_file():
            raise ValueError(f"COLAB_SCRIPT does not exist: {script}")
        return cmd + ["exec", "-s", session, "-f", script]
    if args.action == "status":
        return cmd + ["status", "-s", session]
    return cmd + ["stop", "-s", session]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage a Colab CLI 0.8.1 session for Qwen4 Strata.")
    parser.add_argument(
        "--action",
        choices=("start", "run", "exec", "status", "sessions", "stop"),
        default="start",
    )
    parser.add_argument("--session", default=COLAB_SESSION)
    parser.add_argument("--script", default=COLAB_SCRIPT)
    parser.add_argument("--gpu", default=COLAB_GPU)
    parser.add_argument("--tpu", default=COLAB_TPU)
    parser.add_argument("--high-mem", action="store_true", default=COLAB_HIGH_MEM)
    parser.add_argument("--dry-run", action="store_true", help="Print the command without executing it.")
    args = parser.parse_args(argv)

    try:
        cmd = build_command(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        if "<" in NOTEBOOK_URL or ">" in NOTEBOOK_URL:
            print("note: NOTEBOOK_URL is still a placeholder (reference only; Colab CLI runs local scripts).", file=sys.stderr)
        print(subprocess.list2cmdline(cmd))
        return 0

    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
