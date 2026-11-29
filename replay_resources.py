"""Locate the existing benchmark pools without relocating their contents."""

from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import posixpath


def load(path):
    return json.loads(Path(path).read_bytes())


def legacy_key(value):
    """Give Windows and WSL spellings in historical catalogs the same key."""
    value = str(value).replace("\\", "/")
    if len(value) > 2 and value[1:3] == ":/":
        value = f"/mnt/{value[0].lower()}{value[2:]}"
    return posixpath.normpath(value)


@dataclass(frozen=True)
class ReplayResources:
    model: Path
    adapter: Path
    cloud_manifest: Path
    edge_manifest: Path
    apc_index: Path
    semi2k: Path
    p2: Path
    kkot: Path
    mappings: tuple

    @classmethod
    def from_file(cls, path, *, model=None, adapter=None):
        path = Path(path).resolve(strict=True)
        config = load(path)
        def location(value):
            return (path.parent / legacy_key(value)).resolve()

        try:
            materials = config["materials"]
            manifests = materials["w0_manifests"]
            mappings = [(PurePosixPath(legacy_key(entry["from"])), location(entry["to"]))
                        for entry in config.get("path_mappings", ())]
            if any(not source.is_absolute() for source, _ in mappings):
                raise ValueError("path_mappings.from must be an absolute catalog prefix")
            return cls(model.resolve() if model else location(config["model"]),
                       adapter.resolve() if adapter else location(config["lora"]),
                       location(manifests["cloud"]), location(manifests["edge"]),
                       location(materials.get("apc_index", manifests["cloud"])),
                       location(materials["semi2k"]), location(materials["p2"]),
                       location(materials["kkot"]),
                       tuple(sorted(mappings, key=lambda pair: -len(pair[0].parts))))
        except KeyError as error:
            raise ValueError(f"Missing resource setting {error} in {path}") from error

    def resolve(self, reference, parent):
        key = PurePosixPath(legacy_key(reference))
        for source, directory in self.mappings:
            if key.is_relative_to(source):
                return directory / key.relative_to(source)
        return parent / str(key)

    def check_paths(self):
        for path in (self.model, self.semi2k, self.p2, self.kkot):
            if not path.is_dir():
                raise FileNotFoundError(f"Missing resource directory {path}")
        for path in (self.adapter, self.cloud_manifest, self.edge_manifest, self.apc_index,
                     self.p2 / "cloud/dabits.bin", self.p2 / "edge/dabits.bin",
                     self.p2 / "cloud/triples.bin", self.p2 / "edge/triples.bin",
                     self.kkot / "cloud/snapshot1.bin", self.kkot / "edge/snapshot2.bin"):
            if not path.is_file():
                raise FileNotFoundError(f"Missing resource file {path}")
