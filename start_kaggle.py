#!/usr/bin/env python3
"""Minimal Kaggle launcher for the Qwen4 Strata notebook.

Edit the config values below (or pass CLI flags) before running without --dry-run.
Notes:
- ngrok setup already lives inside the notebook; this script does not manage secrets or tunnels.
- Kaggle CLI 2.2.5 supports push/status/logs, with NO stop/cancel command (cancel in the web UI).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# User config — fill in placeholders before running live
# ---------------------------------------------------------------------------
KAGGLE_CLI = "kaggle"

# Reference only: Kaggle CLI pushes a local folder with kernel-metadata.json, not a URL.
NOTEBOOK_URL = "https://www.kaggle.com/code/tannguyen961/kaggle-qwen4-35b-a3b-strata"
KAGGLE_FOLDER = r"C:\Users\nghoa\Desktop\projects\kaggle-model"  # must contain kernel-metadata.json
KAGGLE_KERNEL = "tannguyen961/kaggle-qwen4-35b-a3b-strata"  # used by `status` / `logs`

# Kaggle --accelerator overrides GPU/TPU booleans in kernel-metadata.json.
# Verified from Kaggle CLI 2.2.5 (`--help` and `_RETIRED_ACCELERATORS`).
# KAGGLE_ACCELERATOR: str | None = None  # use kernel-metadata.json setting
KAGGLE_ACCELERATOR = "NvidiaTeslaT4"  # GPU T4 x2
# KAGGLE_ACCELERATOR = "TpuV5E8"        # TPU v5e-8
# Retired (accepted with warning; server silently substitutes):
# KAGGLE_ACCELERATOR = "NvidiaTeslaP100"  # -> NvidiaTeslaT4
# KAGGLE_ACCELERATOR = "TpuV38"           # -> TpuV5E8
# KAGGLE_ACCELERATOR = "Tpu1VmV38"        # -> TpuV5E8
# KAGGLE_ACCELERATOR = "TpuV232"          # -> CPU
# KAGGLE_ACCELERATOR = "TpuV2256"         # -> CPU

# ---------------------------------------------------------------------------
# Guardrail constants
# ---------------------------------------------------------------------------
RETIRED_ACCELERATORS = {
    "nvidiateslap100": "NvidiaTeslaT4",
    "tpuv38": "TpuV5E8",
    "tpu1vmv38": "TpuV5E8",
    "tpuv232": "CPU",
    "tpuv2256": "CPU",
}


def _require_filled(name: str, value: str | None) -> str:
    if not value or "<" in value or ">" in value:
        raise ValueError(f"{name} is still a placeholder or empty: {value!r}")
    return value


def build_command(args: argparse.Namespace) -> list[str]:
    if args.action == "stop":
        raise ValueError(
            "Kaggle CLI 2.2.5 has no stop/cancel command. Cancel the running kernel in the Kaggle web UI."
        )

    cmd = [KAGGLE_CLI, "kernels", args.action]
    if args.action == "push":
        folder = _require_filled("KAGGLE_FOLDER", args.kaggle_folder)
        if not args.dry_run and not (Path(folder) / "kernel-metadata.json").is_file():
            raise ValueError(f"Missing kernel-metadata.json in KAGGLE_FOLDER: {folder}")
        cmd += ["-p", folder]
        if args.accelerator:
            acc = _require_filled("KAGGLE_ACCELERATOR", args.accelerator)
            replacement = RETIRED_ACCELERATORS.get(acc.lower())
            if replacement:
                print(
                    f"warning: Kaggle accelerator {acc!r} is retired; server substitutes {replacement}.",
                    file=sys.stderr,
                )
            cmd += ["--accelerator", acc]
        return cmd

    kernel = _require_filled("KAGGLE_KERNEL", args.kaggle_kernel)
    return cmd + [kernel]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Push or inspect Qwen4 Strata via Kaggle CLI 2.2.5.")
    parser.add_argument(
        "--action",
        choices=("push", "status", "logs", "stop"),
        default="push",
    )
    parser.add_argument("--kaggle-folder", default=KAGGLE_FOLDER)
    parser.add_argument("--kaggle-kernel", default=KAGGLE_KERNEL)
    parser.add_argument("--accelerator", default=KAGGLE_ACCELERATOR)
    parser.add_argument("--dry-run", action="store_true", help="Print the command without executing it.")
    args = parser.parse_args(argv)

    try:
        cmd = build_command(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        if "<" in NOTEBOOK_URL or ">" in NOTEBOOK_URL:
            print("note: NOTEBOOK_URL is still a placeholder (reference only; Kaggle CLI uses folder/slug).", file=sys.stderr)
        print(subprocess.list2cmdline(cmd))
        return 0

    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
