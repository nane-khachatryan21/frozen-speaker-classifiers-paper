"""Frozen speaker encoders.

``yangwang825/ecapa-tdnn-vox2`` is loaded through SpeechBrain. Utterance-level
filterbank mean normalization stays inside the frozen model. The VoxCeleb2
global embedding mean stored in that checkpoint is not applied.

``Jenthe/ECAPA2`` is the authors' scripted ``ecapa2.pt``. Its license is
CC BY-NC 4.0. Features are computed inside the script. The model card says
``label='embedding'``; the loaded script's forward schema uses
``labels='embedding'``, and that is the keyword this wrapper passes. This is
not ``speechbrain/spkrec-ecapa-voxceleb``, which was trained on VoxCeleb1 as
well as VoxCeleb2.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ENCODERS = {
    "ecapa_vox2": {
        "hf_id": "yangwang825/ecapa-tdnn-vox2",
        "kind": "speechbrain_ecapa",
        "expected_dim": 192,
        "filename": "",
    },
    "ecapa2": {
        "hf_id": "Jenthe/ECAPA2",
        "kind": "ecapa2_jit",
        "expected_dim": 192,
        "filename": "ecapa2.pt",
    },
}

FORBIDDEN_REPOS = {"speechbrain/spkrec-ecapa-voxceleb"}


@dataclass
class EncoderRecord:
    name: str
    hf_id: str
    revision: str
    weight_sha256: str
    embedding_dim: int
    input_layout: str
    output_shape: list[int]
    status: str
    detail: str
    synthetic: bool = True


def configure_huggingface(cache_root: Path) -> None:
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _revision(repo_id: str) -> str:
    from huggingface_hub import model_info

    return model_info(repo_id).sha


def _hash_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _as_vector(output, expected_dim: int) -> np.ndarray:
    import torch

    if isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Encoder returned {type(output)}")
    array = output.detach().cpu().float().numpy()
    squeezed = np.squeeze(array)
    if squeezed.shape == (expected_dim,):
        vector = squeezed
    elif squeezed.ndim == 2 and squeezed.shape[-1] == expected_dim and squeezed.shape[0] == 1:
        vector = squeezed[0]
    else:
        raise RuntimeError(f"Expected a {expected_dim}-d embedding, got shape {array.shape}")
    vector = vector.astype(np.float32)
    if not np.isfinite(vector).all():
        raise RuntimeError("Encoder returned a non-finite embedding")
    return vector


class FrozenEncoder:
    def __init__(self, name: str, cache_root: Path):
        if name not in ENCODERS:
            raise KeyError(f"Unknown encoder {name}")
        self.spec = ENCODERS[name]
        if self.spec["hf_id"] in FORBIDDEN_REPOS:
            raise RuntimeError(f"Refusing forbidden checkpoint {self.spec['hf_id']}")
        self.name = name
        self.cache_root = cache_root
        self.model = None
        self.revision = ""
        self.weight_sha256 = ""
        self.input_layout = ""
        self.output_shape: list[int] = []
        self._ecapa2_caller = None

    def load(self, revision: str | None = None) -> None:
        configure_huggingface(self.cache_root)
        if revision is None:
            try:
                revision = _revision(self.spec["hf_id"])
            except Exception as exc:
                revision = f"unresolved:{type(exc).__name__}"
        self.revision = revision
        if self.spec["kind"] == "speechbrain_ecapa":
            self._load_speechbrain()
        elif self.spec["kind"] == "ecapa2_jit":
            self._load_ecapa2()
        else:
            raise RuntimeError(f"Unsupported encoder kind {self.spec['kind']}")

    def _load_speechbrain(self) -> None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise ImportError(
                "Could not import speechbrain.inference.speaker.EncoderClassifier. "
                "Install SpeechBrain 1.0 or newer; the old speechbrain.pretrained path is not used."
            ) from exc

        from speechbrain.utils.fetching import FetchConfig

        savedir = self.cache_root / "models" / self.name
        savedir.mkdir(parents=True, exist_ok=True)
        fetch_config = FetchConfig()
        if self.revision and not self.revision.startswith("unresolved"):
            fetch_config = FetchConfig(revision=self.revision, allow_updates=True)
        self.model = EncoderClassifier.from_hparams(
            source=self.spec["hf_id"],
            savedir=str(savedir),
            run_opts={"device": "cpu"},
            fetch_config=fetch_config,
        )
        self.model.eval()
        weight_files = [path for path in savedir.rglob("*") if path.is_file() and path.suffix in {".ckpt", ".pt", ".bin", ".th"}]
        if not weight_files:
            weight_files = [path for path in savedir.rglob("*") if path.is_file() and "ckpt" in path.name]
        if not weight_files:
            raise RuntimeError(f"No checkpoint files found in {savedir}")
        self.weight_sha256 = _hash_files(weight_files)

    def _load_ecapa2(self) -> None:
        import torch
        from huggingface_hub import hf_hub_download

        kwargs = {"repo_id": self.spec["hf_id"], "filename": self.spec["filename"]}
        if self.revision and not self.revision.startswith("unresolved"):
            kwargs["revision"] = self.revision
        model_path = Path(hf_hub_download(**kwargs))
        self.weight_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.model = torch.jit.load(str(model_path), map_location="cpu")
        self.model.eval()

    def embed(self, waveform: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Encoder is not loaded")
        waveform = np.asarray(waveform, dtype=np.float32)
        if self.spec["kind"] == "speechbrain_ecapa":
            vector, shape = self._embed_speechbrain(waveform)
        else:
            vector, shape = self._embed_ecapa2(waveform)
        if vector.shape != (self.spec["expected_dim"],):
            raise RuntimeError(f"{self.name} produced shape {vector.shape}, expected {(self.spec['expected_dim'],)}")
        self.output_shape = shape
        return vector

    def _embed_speechbrain(self, waveform: np.ndarray) -> tuple[np.ndarray, list[int]]:
        import torch

        wavs = torch.from_numpy(waveform).float().unsqueeze(0)
        lengths = torch.ones(wavs.shape[0])
        modules = self.model.mods
        features = modules.compute_features(wavs)
        features = modules.mean_var_norm(features, lengths)
        try:
            raw = modules.embedding_model(features, lengths)
        except TypeError:
            raw = modules.embedding_model(features)
        self.input_layout = "(1, samples) waveform into frozen fbank and embedding modules; embedding mean-norm skipped"
        return _as_vector(raw, self.spec["expected_dim"]), list(raw.shape)

    def _embed_ecapa2(self, waveform: np.ndarray) -> tuple[np.ndarray, list[int]]:
        import torch

        if self._ecapa2_caller is None:
            self._ecapa2_caller, self.input_layout = self._probe_ecapa2(waveform)
        tensor = self._ecapa2_caller(waveform)
        with torch.inference_mode():
            with torch.jit.optimized_execution(False):
                raw = self.model(tensor, labels="embedding")
        return _as_vector(raw, self.spec["expected_dim"]), list(raw.shape)

    def _probe_ecapa2(self, waveform: np.ndarray):
        import torch

        candidates = {
            "(1, samples)": lambda wav: torch.from_numpy(wav).float().unsqueeze(0),
            "(samples,)": lambda wav: torch.from_numpy(wav).float(),
            "(1, 1, samples)": lambda wav: torch.from_numpy(wav).float().view(1, 1, -1),
        }
        errors = []
        for layout, builder in candidates.items():
            tensor = builder(waveform)
            try:
                with torch.inference_mode():
                    with torch.jit.optimized_execution(False):
                        raw = self.model(tensor, labels="embedding")
                _as_vector(raw, self.spec["expected_dim"])
                return builder, f"{layout}; scripted keyword labels='embedding'"
            except Exception as exc:
                errors.append(f"{layout}: {exc}")
        raise RuntimeError("ECAPA2 rejected every waveform layout. " + " | ".join(errors))

    def record(self, status: str, detail: str, synthetic: bool = True) -> EncoderRecord:
        return EncoderRecord(
            name=self.name,
            hf_id=self.spec["hf_id"],
            revision=self.revision,
            weight_sha256=self.weight_sha256,
            embedding_dim=self.spec["expected_dim"] if status == "ok" else 0,
            input_layout=self.input_layout,
            output_shape=self.output_shape,
            status=status,
            detail=detail,
            synthetic=synthetic,
        )
