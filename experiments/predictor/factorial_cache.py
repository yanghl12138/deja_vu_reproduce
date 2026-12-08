"""Audited deletion of reconstructible raw cache only, never provenance/results."""
from pathlib import Path

import torch

from experiments.predictor.factorial_core import atomic_json, file_hash, read_json, versioned
from experiments.predictor.factorial_data import LayerShards
from experiments.predictor.factorial_space import guarded


@guarded("prune")
def prune_layer_cache(folder, predictor_folders):
    folder = Path(folder).resolve()
    data = LayerShards(folder)  # Verify every shard/hash before considering deletion.
    manifest = data.meta
    references = []
    for predictor_folder in predictor_folders:
        predictor_folder = Path(predictor_folder)
        status = read_json(predictor_folder / "status.json")
        if status["status"] != "completed":
            raise ValueError("Cannot prune data needed by incomplete training")
        for name, sha in status["products"].items():
            if file_hash(predictor_folder / name) != sha:
                raise ValueError("Cannot prune: final checkpoint hash mismatch")
        pointer = read_json(predictor_folder / "resume.json")
        if file_hash(predictor_folder / pointer["file"]) != pointer["sha256"]:
            raise ValueError("Cannot prune: recovery state is invalid")
        checkpoint = torch.load(predictor_folder / "last.pt", map_location="cpu", mmap=True, weights_only=False)
        key = "train_hash" if manifest["pool_manifest"]["pool"] == "train" else "valid_hash"
        if checkpoint["identity"][key] != manifest["manifest_hash"]:
            raise ValueError("Cannot prune: checkpoint references a different cache")
        references.append(str(predictor_folder.resolve()))
    if not references:
        raise ValueError("Cannot prune without completed references")
    paths = []
    for shard in manifest["shards"]:
        for kind in ("features", "importance"):
            path = (folder / shard[kind]["file"]).resolve()
            if path.parent != folder or path.suffix != ".npy":
                raise ValueError("Unsafe raw-cache deletion path")
            paths.append(path)
    data._arrays = None  # Close mmap references before unlinking raw shards.
    status = read_json(folder / "status.json")
    # Write intent first, so a partial cleanup is a recoverable rebuild, not a
    # corrupt cache presented as completed. Manifest and all checksums stay.
    atomic_json(folder / "status.json", versioned(status="pruned", identity=status["identity"],
        manifest_hash=manifest["manifest_hash"], completed_references=references,
        reconstruction="same frozen pool/model/code and shard checksums required"))
    for path in paths:
        path.unlink()
    return {"raw_files_removed": len(paths), "manifest_hash": manifest["manifest_hash"], "references": references}
