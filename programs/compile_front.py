"""Build the five public stages from the fixed five-token MPC source."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

STAGES = ("norm", "attention", "post", "router", "combine")
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    release = HERE.parent
    parser.add_argument("--output", type=Path, default=release/"build/front")
    args = parser.parse_args()
    compiler = release/"vendor/MP-SPDZ/compile.py"
    source = (HERE/"front/attention_p0.mpc").read_text()
    for mode in range(len(STAGES)):
        selector = f"@if_(mode == {mode})"
        if source.count(selector) != 1:
            raise ValueError(f"Expected one {selector}")
        source = source.replace(selector, f"@compile_stage({mode})")
    anchor = "check_mode = public_int()"
    source = source.replace(anchor, """
runtime_error_if(mode != FRONT_STAGE, 'unexpected mode for compiled stage')
def compile_stage(stage):
    def register(body):
        if stage == FRONT_STAGE:
            body()
        return body
    return register

check_mode = public_int()""")
    env = {**os.environ, "PRIME_P0_WIDTH": "256", "PRIME_P0_NORM_GROUP": "8"}
    target = args.output.resolve()
    target.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix=".compile-", dir=target.parent) as tmp:
        for mode, name in enumerate(STAGES):
            stage = Path(tmp)/name
            stage.mkdir()
            program = stage/f"attention_{name}.mpc"
            program.write_text(f"FRONT_STAGE = {mode}\n" + source)
            cmd = [sys.executable, "-B", str(compiler), "-R", "128",
                   "--preserve-mem-order", str(program)]
            subprocess.run(cmd, cwd=stage, env=env, check=True)
            shutil.copytree(stage/"Programs", target/name/"Programs",
                            ignore=shutil.ignore_patterns("Public-Input", "Source"))


if __name__ == "__main__":
    main()
