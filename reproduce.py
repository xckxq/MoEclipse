#!/usr/bin/env python3
"""Download a MoEclipse release and run it from its own local directory."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.parse import quote
from urllib.request import urlopen


CHUNK = 1024 * 1024


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def release_file(base, name):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"Invalid release filename: {name}")
    if base.startswith("https://"):
        return urlopen(base.rstrip("/") + "/" + quote(name), timeout=120)
    return (Path(base).expanduser() / name).open("rb")


def stage_asset(base, downloads, name, spec):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"Invalid release filename: {name}")
    if not base.startswith("https://"):
        local = Path(base).expanduser() / name
        if local.stat().st_size != spec["bytes"] or digest(local) != spec["sha256"]:
            raise ValueError(f"Release checksum mismatch: {name}")
        return local.resolve()
    path = downloads / name
    if path.is_file() and path.stat().st_size == spec["bytes"] and digest(path) == spec["sha256"]:
        return path
    print(f"Downloading {name} ({spec['bytes']:,} bytes)", flush=True)
    pending = downloads / (name + ".download")
    with release_file(base, name) as source, pending.open("wb") as dest:
        shutil.copyfileobj(source, dest, CHUNK)
    if pending.stat().st_size != spec["bytes"] or digest(pending) != spec["sha256"]:
        raise ValueError(f"Release checksum mismatch: {name}")
    pending.replace(path)
    return path


def release_index(base, root):
    with release_file(base, "SHA256SUMS") as sums:
        pins = dict((name, sha) for sha, name in (line.split("  ", 1) for line in sums.read().decode("ascii").splitlines()))
    with release_file(base, "manifest.json") as source:
        raw = source.read()
    if hashlib.sha256(raw).hexdigest() != pins.get("manifest.json"):
        raise ValueError("Release manifest checksum mismatch")
    identity = root / ".release-sha256"
    if identity.exists() and identity.read_text().strip() != pins["manifest.json"]:
        raise ValueError("This directory is bound to a different release. Choose a separate --root.")
    manifest = json.loads(raw)
    files = manifest["archives"] | manifest["files"] | manifest["model"]["volumes"]
    if any(pins.get(name) != spec["sha256"] for name, spec in files.items()):
        raise ValueError("Release checksum and manifest lists differ")
    identity.write_text(pins["manifest.json"] + "\n", encoding="ascii")
    return manifest, files


def unpack(path, root, zstd=None):
    if zstd is None:
        with tarfile.open(path, "r:gz") as archive:
            archive.extractall(root, filter="data")
        return
    with subprocess.Popen([zstd, "-dc", "--", path], stdout=subprocess.PIPE) as decoder:
        with tarfile.open(fileobj=decoder.stdout, mode="r|") as archive:
            archive.extractall(root, filter="data")
        if decoder.wait():
            raise RuntimeError(f"Decompression failed: {path.name}")


def provision(env_root):
    recipe = load(env_root / "environment.json")
    packages = env_root / "ubuntu"
    missing = []
    for name, spec in recipe["ubuntu"].items():
        if name == "zstd":
            continue
        query = subprocess.run(["dpkg-query", "-W", "-f=${db:Status-Status} ${Version}", name],
                               capture_output=True, text=True)
        status, _, version = query.stdout.strip().partition(" ")
        minimum = spec.get("minimum_version", spec["version"])
        adequate = status == "installed" and subprocess.run(
            ["dpkg", "--compare-versions", version, "ge", minimum]).returncode == 0
        if not adequate:
            missing.append(str(packages / spec["file"]))
    if missing:
        subprocess.run(["sudo", "apt-get", "-o", "Dir::Etc::sourcelist=/dev/null",
                        "-o", "Dir::Etc::sourceparts=-", "install", "--no-install-recommends", *missing],
                       check=True)
    zstd = env_root / "tools/usr/bin/zstd"
    if not zstd.exists():
        subprocess.run(["dpkg-deb", "-x", packages / recipe["ubuntu"]["zstd"]["file"], env_root / "tools"],
                       check=True)
    return zstd


def install(base, root, mode, assets=None):
    default_assets = root / "assets"
    assets = assets if assets is not None else default_assets
    downloads = root / "downloads" if assets == default_assets else assets / ".downloads"
    receipts = root / "installed"
    manifest, specs = release_index(base, root)
    location = root / ".asset-directory"
    if location.exists() and location.read_text().strip() != str(assets):
        raise ValueError("This installation already has an asset directory. Use the same --assets-dir.")
    location.write_text(str(assets) + "\n")
    for directory in (assets, downloads, receipts):
        directory.mkdir(parents=True, exist_ok=True)

    def archive(name, target, zstd=None):
        receipt = receipts / name
        if receipt.exists():
            return
        path = stage_asset(base, downloads, name, specs[name])
        print(f"Extracting {name}", flush=True)
        unpack(path, target, zstd)
        receipt.write_text(specs[name]["sha256"] + "\n", encoding="ascii")

    env_root = root / "environment"
    env_root.mkdir(exist_ok=True)
    archive(manifest["environment_archive"], env_root)
    zstd = provision(env_root)
    archive(manifest["source_archive"], root, zstd)
    for name in manifest["profiles"][mode]["archives"]:
        archive(name, assets, zstd)

    if mode in ("quick", "both"):
        adapter = "final_adapter_state.pt"
        target = assets / adapter
        if not target.is_file() or digest(target) != specs[adapter]["sha256"]:
            path = stage_asset(base, downloads, adapter, specs[adapter])
            pending = target.with_suffix(".download")
            shutil.copyfile(path, pending)
            pending.replace(target)
        for name, spec in manifest["model"]["files"].items():
            target = assets / "model" / name
            marker = receipts / name
            if marker.is_file() and target.is_file() and target.stat().st_size == spec["bytes"]:
                continue
            whole = hashlib.sha256()
            pending = target.with_suffix(".download")
            with pending.open("wb") as output:
                for volume in spec["parts"]:
                    path = stage_asset(base, downloads, volume, specs[volume])
                    with path.open("rb") as shard:
                        while block := shard.read(CHUNK):
                            whole.update(block)
                            output.write(block)
            if pending.stat().st_size != spec["bytes"] or whole.hexdigest() != spec["sha256"]:
                raise ValueError(f"Model shard checksum mismatch: {name}")
            pending.replace(target)
            marker.write_text(spec["sha256"] + "\n", encoding="ascii")
            print(f"Verified upstream model shard {name}", flush=True)
    return root / "MoEclipse", assets, env_root


def environment(env_root):
    env = dict(os.environ)
    for name in ("PYTHONHOME", "LD_PRELOAD", "LD_LIBRARY_PATH", "MOECLIPSE_FRESH_TENSOR_CATALOG",
                 "MOECLIPSE_FRESH_TENSORS"):
        env.pop(name, None)
    env.update(PATH="/usr/sbin:/usr/bin:/sbin:/bin", PYTHONNOUSERSITE="1",
               PYTHONPATH=str(env_root / "python"), CUDA_HOME=str(env_root / "cuda"))
    return env


def command(repo, env, *args, prefix=()):
    subprocess.run([*prefix, sys.executable, "-B", *map(str, args)], cwd=repo, env=env, check=True)


def quick_setup(root, repo, assets, env):
    local = root / "quick-local"
    local.mkdir(mode=0o700, exist_ok=True)
    for name in ("apc", "p2"):
        link = local / name
        target = assets / "benchmark" / name
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
        if link.resolve(strict=True) != target:
            raise ValueError(f"Wrong replay binding: {link}")
    snapshots = local / "kkot"
    if not snapshots.exists():
        with TemporaryDirectory(prefix=".snapshot-", dir=local) as directory:
            staged = Path(directory)
            (staged / "p2").symlink_to(local / "p2", target_is_directory=True)
            with TemporaryDirectory(prefix="moeclipse-kkot-") as scratch:
                command(repo, env, "prepare_materials.py", "snapshot", staged, scratch,
                        prefix=("unshare", "--user", "--map-root-user", "--net", "--"))
            (staged / "kkot").rename(snapshots)
    config = local / "resources.json"
    if not config.is_file():
        command(repo, env, "load_prebuilt.py", "quick", "--assets", assets, "--model", assets / "model",
                "--adapter", assets / "final_adapter_state.pt", "--local-replay", local, "--config", config)
    return config


def run(root, repo, assets, env, mode, phase, setup_only):
    result = root / "results"
    result.mkdir(exist_ok=True)
    if mode in ("quick", "both"):
        config = quick_setup(root, repo, assets, env)
        if not setup_only and mode == "quick":
            command(repo, env, "demo.py", "quick-demo", "--config", config, "--network", "local",
                    "--run-root", result / "quick", "--token-id-output")
    if mode in ("full", "both"):
        cache = root / "full-static"
        if not cache.exists():
            command(repo, env, "load_prebuilt.py", "full", "--assets", assets, "--private-apc",
                    assets / "benchmark/apc", "--cache", cache)
        if not setup_only and mode == "full":
            run_dir = result / ("full-" + str(time.time_ns()))
            phases = ("prepare", "run") if phase == "all" else (phase,)
            for action in phases:
                command(repo, env, "demo.py", "full-reproduction", action, "--cache", cache,
                        "--stock", root / "full-stock", "--output", run_dir / action)


@contextmanager
def install_lock(root):
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (root / ".reproduction.lock").open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quick", "full", "both"), help="both installs both modes")
    parser.add_argument("--release", required=True, help="Release asset base HTTPS URL or a local asset directory")
    parser.add_argument("--root", type=Path, default=Path.home() / ".local/share/moeclipse-v1")
    parser.add_argument("--assets-dir", type=Path, help="Optional separate disk for public assets and downloads")
    parser.add_argument("--setup-only", action="store_true", help="Install and check resources without online inference")
    parser.add_argument("--phase", choices=("all", "prepare", "run"), default="all", help="Full Reproduction phase")
    args = parser.parse_args()
    distro = platform.freedesktop_os_release() if sys.platform == "linux" else {}
    if (distro.get("ID"), distro.get("VERSION_ID"), platform.machine(), sys.version_info[:2]) != (
            "ubuntu", "24.04", "x86_64", (3, 12)):
        parser.error("Use Ubuntu 24.04 x86-64 with the system Python 3.12")
    root = args.root.expanduser().resolve()
    if any(char.isspace() for char in str(root)) or root.is_relative_to("/mnt"):
        parser.error("Use a Linux filesystem --root without whitespace")
    assets = args.assets_dir.expanduser().resolve() if args.assets_dir else None
    if assets is not None and any(char.isspace() for char in str(assets)):
        parser.error("Use an --assets-dir without whitespace")
    os.umask(0o077)
    with install_lock(root):
        repo, assets, env_root = install(args.release, root, args.mode, assets)
        run(root, repo, assets, environment(env_root), args.mode, args.phase, args.setup_only)


if __name__ == "__main__":
    main()
