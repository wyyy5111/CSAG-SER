"""Local XLS-R 2B adapter. The released pretraining checkpoint provides frozen representations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


class SecondModelLocalAdapter:
    name = "second_model"

    def __init__(self, local_path: str, device: str = "mps", dtype: str | None = None,
                 layer: str = "last"):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

        self.torch = torch
        self.path = str(local_path)
        self.device = device
        self.layer = layer
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.path)
        self.do_normalize = bool(self.feature_extractor.do_normalize)
        self.dtype = getattr(torch, dtype) if dtype else torch.float32
        model, loading_info = Wav2Vec2Model.from_pretrained(
            self.path, dtype=self.dtype, output_loading_info=True)
        self.loading_info = {k: (list(v) if not isinstance(v, str) else v)
                             for k, v in loading_info.items()}
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = self.model.config
        self.hidden = cfg.hidden_size
        self.sr = 16000
        self.frame_rate = 50.0            # conv strides multiply to 320 samples
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.fingerprint = self._fingerprint()

    def _fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(b"second-model-local-v1")
        h.update(str(self.path).encode())
        for f in ["config.json", "preprocessor_config.json"]:
            p = Path(self.path) / f
            if p.exists():
                h.update(p.read_bytes())
        h.update(self.layer.encode())
        h.update(str(self.dtype).encode())
        return h.hexdigest()[:32]

    def n_frames_for(self, n_samples: int) -> int:
        t = self.torch
        return int(self.model._get_feat_extract_output_lengths(t.tensor([n_samples])).item())

    def _prep(self, waves: list[np.ndarray]):
        feats = self.feature_extractor(waves, sampling_rate=self.sr, return_tensors="pt",
                                       padding=True, return_attention_mask=True,
                                       do_normalize=self.do_normalize)
        return (feats.input_values.to(self.device, dtype=self.dtype),
                feats.attention_mask.to(self.device))

    def encode_single(self, wave: np.ndarray) -> dict:
        """Encode one utterance. Frames, valid_mask, frame times, audio sample count."""
        torch = self.torch
        n = len(wave)
        iv, am = self._prep([wave])
        with torch.no_grad():
            out = self.model(input_values=iv, attention_mask=am)
        hs = out.last_hidden_state.to(torch.float32).cpu().numpy()[0]
        t = len(hs)
        times = (np.arange(t) + 0.5) / self.frame_rate
        valid = times < (n / self.sr)
        if valid.sum() == 0:
            valid[0] = True
        return {"features": hs, "valid_mask": valid, "frame_times_s": times,
                "actual_audio_samples": n, "checkpoint_fingerprint": self.fingerprint,
                "n_frames": t}

    def encode(self, wave: np.ndarray) -> dict:
        r = self.encode_single(wave)
        f, v = r["features"], r["valid_mask"]
        fv = f[v]
        pooled = np.concatenate([fv.mean(axis=0), fv.std(axis=0)])
        return {"pooled": pooled.astype(np.float32), "n_valid_frames": int(v.sum()),
                "n_frames": int(len(v)), "frame_times_s": r["frame_times_s"],
                "valid_mask": v, "actual_audio_samples": r["actual_audio_samples"],
                "checkpoint_fingerprint": self.fingerprint}

    def provenance(self) -> dict:
        cfg = json.loads((Path(self.path) / "config.json").read_text())
        return {"family": "wav2vec2", "architectures": cfg.get("architectures"),
                "hidden_size": self.hidden, "num_hidden_layers": cfg.get("num_hidden_layers"),
                "frame_rate_hz": self.frame_rate, "params_total": self.param_count,
                "do_normalize": self.do_normalize, "device": self.device,
                "dtype_used": str(self.dtype),
                "loading_info": self.loading_info,
                "fingerprint": self.fingerprint,
                "notes": ["no extra tokens added by this architecture",
                          "waveform layer-norm discards absolute gain (recorded, not disabled)"]}
