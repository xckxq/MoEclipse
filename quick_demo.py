"""Run the standalone MoEclipse benchmark replay."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from replay_resources import ReplayResources, load


HERE = Path(__file__).resolve().parent
TOKEN_LINE = "MOECLIPSE_TOKEN_ID "


def load_tokenizer(model):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(model / "tokenizer.json"))


def run_args(args, path=str):
    argv = ["run", "--config", path(args.config), "--network", args.network]
    for key in ("model", "adapter", "run_root"):
        value = getattr(args, key)
        if value is not None:
            argv += [f"--{key.replace('_', '-')}", path(value)]
    return argv


def windows_command(args):
    prefix = ["wsl.exe", "-d", args.wsl_distro, "--exec"]

    def translate(flag, value):
        output = subprocess.check_output([*prefix, "wslpath", flag, str(value)], stderr=subprocess.PIPE)
        return output.decode("utf-8").strip()

    def linux(path):
        return translate("-u", path.resolve(strict=True))

    argv = [*prefix, "python3", "-B", linux(Path(__file__)), *run_args(args, linux)]
    if args.token_id_output:
        return argv, None
    model = args.model if args.model is not None else Path(load(args.config)["model"])
    if not model.is_absolute() and model.as_posix().startswith("/"):
        model = Path(translate("-w", model.as_posix()))
    return argv, load_tokenizer(args.config.parent / model)


def run_backend(args):
    if not args.isolated:
        argv = ["unshare", "--user", "--map-root-user", "--mount", "--net", "--",
                sys.executable, "-B", str(Path(__file__).resolve()), *run_args(args, lambda path: str(path.resolve())),
                "--isolated", "--wsl-token-protocol"]
        os.execvp(argv[0], argv)

    from network import configure
    from replay import run

    resources = ReplayResources.from_file(args.config, model=args.model, adapter=args.adapter)

    def show_result(token):
        print(TOKEN_LINE + str(token), flush=True)

    run(resources, configure(args.network), show_result, run_root=args.run_root)
    return 0


def show_replay(args):
    from quick_terminal import show_run

    args.run_root = args.run_root or HERE / "runs"
    args.run_root.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        command, tokenizer = windows_command(args)
    else:
        command = [sys.executable, "-B", str(Path(__file__).resolve()), *run_args(args)]
        tokenizer = None
        if not args.token_id_output:
            model = ReplayResources.from_file(args.config, model=args.model, adapter=args.adapter).model
            tokenizer = load_tokenizer(model)
    return show_run([*command, "--wsl-token-protocol"], args.run_root, args.network, tokenizer)


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.stderr.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "prepare"), default="run")
    parser.add_argument("--config", type=Path, default=HERE / "resources.local.json")
    parser.add_argument("--network", type=str.lower, choices=("lan", "local"), default="lan")
    parser.add_argument("--model", type=Path, help="Override the model directory in the resource config")
    parser.add_argument("--adapter", type=Path, help="Override the LoRA file in the resource config")
    parser.add_argument("--output", type=Path, help="New material directory for prepare")
    parser.add_argument("--run-root", type=Path, help="Directory for online result metadata")
    parser.add_argument("--verify-only", action="store_true", help="Verify an existing --output material directory")
    parser.add_argument("--wsl-distro", default="Ubuntu")
    parser.add_argument("--token-id-output", action="store_true", help="Print the token ID without decoding")
    parser.add_argument("--wsl-token-protocol", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--isolated", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        args.config = args.config.resolve()
        if args.model is not None:
            args.model = args.model.resolve()
        if args.adapter is not None:
            args.adapter = args.adapter.resolve()
        if args.run_root is not None:
            args.run_root = args.run_root.resolve()
            args.run_root.mkdir(parents=True, exist_ok=True)
        if args.command == "prepare":
            from prepare import prepare_cli

            return prepare_cli(args)
        if args.output is not None or args.verify_only:
            raise ValueError("--output and --verify-only are prepare options")
        if not args.config.is_file():
            raise FileNotFoundError(f"Resource config missing at {args.config}. See resources.example.json.")
        if args.wsl_token_protocol:
            return run_backend(args)
        return show_replay(args)
    except (OSError, RuntimeError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as error:
        print(f"MoEclipse {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
