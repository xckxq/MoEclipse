"""Rich presentation for the Quick Demo launcher."""

import re
import subprocess
import uuid

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

from replay import LAYERS, LENGTH, PROMPT
from replay_resources import load


LAYER_DONE = re.compile(r"Layer (\d+)/\d+ complete \(")
RESULT_PATH = re.compile(r"Result .*/(replay-[0-9a-f]{12})/result\.json$")


def show_run(command, run_root, network, tokenizer):
    console = Console()
    width = min(console.width, 76)
    profile = "LAN" if network == "lan" else "Local"
    console.print(Panel(Group(
        Text("MoEclipse", style="bold bright_cyan"),
        Text("OLMoE-1B-7B-0125-Instruct", style="bold"),
        Text(f"{LAYERS} layers  ·  64 experts  ·  Top-8  ·  LoRA rank 8", style="dim"),
        Text(f"R128 / Q20  ·  {profile} network", style="dim"),
    ), width=width, border_style="cyan", padding=(0, 1)))
    console.print(Text.assemble(("User input  ", "bold"), PROMPT, (f"  ·  {LENGTH} tokens", "dim")))
    console.print("[yellow]Benchmark replay[/yellow] [dim]· Public prompt only. Material reuse is unsafe in production.[/dim]")

    log_path = run_root / f"quick-demo-{uuid.uuid4().hex[:12]}.log"
    result_path = None
    progress = Progress(
        SpinnerColumn(style="cyan"),
        TextColumn("{task.description}", style="bold"),
        BarColumn(bar_width=24, complete_style="cyan", finished_style="green"),
        TextColumn("{task.completed:.0f}/{task.total:.0f} layers", style="dim"),
        console=console,
    )
    task = progress.add_task("Loading runtime", total=LAYERS)
    with log_path.open("x", encoding="utf-8", buffering=1) as log, progress:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as child:
            for line in child.stdout:
                log.write(line)
                if line.startswith("Input  "):
                    console.print("[green]Precomputed materials loaded[/green]")
                    progress.update(task, description="Secure inference")
                elif match := LAYER_DONE.match(line):
                    progress.update(task, completed=int(match[1]))
                elif line.startswith("Full-vocabulary secure readout"):
                    progress.update(task, description="Secure readout")
                elif match := RESULT_PATH.fullmatch(line.rstrip()):
                    result_path = run_root / match[1] / "result.json"
            code = child.wait()
        finished = code == 0 and result_path is not None
        progress.update(task, description="Inference complete" if finished else "Inference stopped")

    if not finished:
        console.print("[red]Benchmark replay could not finish.[/red]")
        show_log(console, log_path, run_root)
        return code or 1
    result = load(result_path)
    log_path = log_path.rename(result_path.with_name("terminal.log"))
    show_result(console, result, tokenizer, width)
    show_log(console, log_path, run_root)
    return 0


def show_result(console, result, tokenizer, width):
    token = result["token_id"]
    reply = f"Token {token}"
    if tokenizer is not None:
        decoded = tokenizer.decode([token], skip_special_tokens=False).strip()
        if decoded and "\ufffd" not in decoded:
            reply = decoded
    heading = Text(reply, style="bold bright_green")
    if reply != f"Token {token}":
        heading.append(f"  ·  Token {token}", style="dim")
    console.print(Panel(heading, title="Model reply", title_align="left",
                        border_style="green", width=width, padding=(0, 1)))

    tokens = result["tokens"]
    seconds = result["online_seconds"]
    mb = result["cloud_edge_loopback_tx_bytes"] / 1_000_000
    metrics = Table.grid(padding=(0, 3))
    metrics.add_row(Text(f"{seconds / tokens:.2f} s/token", style="bold bright_cyan"),
                    Text(f"{mb / tokens:,.2f} MB/token", style="bold bright_cyan"))
    metrics.add_row(Text(f"{seconds:.2f} s online total", style="dim"),
                    Text(f"{mb:,.2f} MB total communication", style="dim"))
    console.print(Panel(metrics, title="Online performance", title_align="left",
                        border_style="cyan", width=width, padding=(0, 1)))

    memory = Table(title="Peak memory per role process", title_justify="left", box=box.SIMPLE,
                   header_style="bold", padding=(0, 1))
    for role in ("Cloud", "Edge", "Device"):
        memory.add_column(role, justify="right")
    memory.add_row(*(f"{result['resources'][role]['peak_rss_bytes'] / (1 << 20):,.1f} MiB"
                     for role in ("cloud", "edge", "device")))
    console.print(memory)


def show_log(console, log_path, run_root):
    console.print(Text.assemble(("Detailed log  ", "dim"),
                                (log_path.relative_to(run_root).as_posix(), f"link {log_path.as_uri()}")))
