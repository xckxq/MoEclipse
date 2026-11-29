"""MoEclipse public demo entry point."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    command = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    quick = modes.add_parser("quick-demo", help="Run the CPU benchmark replay")
    source = quick.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Resource configuration for an existing benchmark pool")
    source.add_argument("--prepare-to", type=Path, help="Prepare an independent benchmark pool in a new directory")
    quick.add_argument("--model", type=Path, help="Pinned model directory")
    quick.add_argument("--adapter", type=Path, help="Pinned LoRA checkpoint")
    quick.add_argument("--network", choices=("local", "lan"), default="local")
    quick.add_argument("--run-root", type=Path, help="Output directory for result metadata")
    quick.add_argument("--token-id-output", action="store_true", help="Print the token ID without decoding")
    quick.add_argument("--wsl-distro", default="Ubuntu")
    full = modes.add_parser("full-reproduction", help="Run the one-use fresh material workflow")
    phases = full.add_subparsers(dest="phase", required=True)
    init = phases.add_parser("init", help="Initialize or reuse the static model cache")
    init.add_argument("--model", type=Path, required=True, help="Pinned OLMoE model directory")
    init.add_argument("--adapter", type=Path, required=True, help="Pinned LoRA checkpoint")
    source = init.add_mutually_exclusive_group()
    source.add_argument("--factor-dir", type=Path, help="Path containing the pinned Q20 LoRA factors")
    source.add_argument("--reuse-tensors", type=Path, help="Existing pinned W0/APC tensor catalog")
    prepare = phases.add_parser("prepare", help="Prepare only the missing fresh material")
    run = phases.add_parser("run", help="Execute online inference using locally prepared material")
    for phase in (init, prepare, run):
        phase.add_argument("--cache", type=Path, required=True, help="Persistent static cache directory")
        phase.add_argument("--isolated", action="store_true", help=argparse.SUPPRESS)
    for phase in (prepare, run):
        phase.add_argument("--stock", type=Path, required=True, help="One authoritative local material directory")
        phase.add_argument("--output", type=Path, required=True, help="New directory for compact results")
    args = parser.parse_args(command)

    if args.mode == "full-reproduction":
        if os.name == "nt":
            full.error("Run Full Reproduction with python3 from Ubuntu in WSL 2")
        from fresh_request.launcher import launch

        args.command = command
        try:
            return launch(args)
        except (OSError, RuntimeError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as error:
            print(f"MoEclipse {error}", file=sys.stderr, flush=True)
            return 1

    runner = Path(__file__).resolve().with_name("quick_demo.py")
    if args.prepare_to:
        if args.model is None or args.adapter is None:
            quick.error("--prepare-to requires --model and --adapter")
        if args.run_root or args.token_id_output:
            quick.error("--run-root and --token-id-output require --config")
        command = ["prepare", "--output", str(args.prepare_to)]
    else:
        command = ["run", "--config", str(args.config), "--network", args.network]
        if args.run_root:
            command += ["--run-root", str(args.run_root)]
        if args.token_id_output:
            command.append("--token-id-output")
    for option in ("model", "adapter"):
        value = getattr(args, option)
        if value is not None:
            command += [f"--{option}", str(value)]
    command += ["--wsl-distro", args.wsl_distro]
    return subprocess.call([sys.executable, "-B", str(runner), *command])


if __name__ == "__main__":
    raise SystemExit(main())
