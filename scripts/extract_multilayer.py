#!/usr/bin/env python
"""Save pooled hidden states from the specified Whisper encoder layers before final normalization."""
import sys
import time

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import soundfile as sf
import torch

from csag import data as D
from csag.util import PROJECT_ROOT, log

LAYERS = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else
                           list(range(2, 33, 2)))]
task = sys.argv[1] if len(sys.argv) > 1 else "emodb"
torch.set_num_threads(4)

from transformers import WhisperFeatureExtractor, WhisperModel

path = D.load_configs()["paths"]["models"]["whisper"]["local_path"]
fx = WhisperFeatureExtractor.from_pretrained(path)
model = WhisperModel.from_pretrained(path, dtype=torch.float32)
enc = model.encoder.eval()
del model
for p in enc.parameters():
    p.requires_grad_(False)

df = D.load_manifest()
sub = df[df.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
log(f"multilayer: {task} n={len(sub)} layers={LAYERS}")

captured: dict[int, torch.Tensor] = {}
hooks = []
for li in LAYERS:
    def mk(li, name):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            captured[li] = h.detach()
        return hook
    hooks.append(enc.layers[li - 1].register_forward_hook(mk(li, f"layer{li}")))

feats = {li: [] for li in LAYERS}
t0 = time.time()
with torch.no_grad():
    for i, row in enumerate(sub.itertuples()):
        w, sr = sf.read(row.path, dtype="float32")
        w = np.ascontiguousarray(w[:sr * 30])
        iv = fx([w], sampling_rate=16000, return_tensors="pt", padding="longest",
                return_attention_mask=False).input_features
        # Whisper's released encoder hard-requires 3000 mel frames; run the same math on the
        # unpadded mel (the stored layers use variable lengths).
        import torch.nn.functional as F
        x = F.gelu(enc.conv1(iv))
        x = F.gelu(enc.conv2(x))
        x = x.permute(0, 2, 1)
        T = x.shape[1]
        h = x + enc.embed_positions.weight[:T].unsqueeze(0)
        for layer in enc.layers:
            out = layer(h, None)
            h = out[0] if isinstance(out, (tuple, list)) else out
        _ = enc.layer_norm(h)
        T = captured[LAYERS[0]].shape[1]
        times = (np.arange(T) + 0.5) * 0.02
        nvalid = max(1, int(np.searchsorted(times, len(w) / 16000)))
        for li in LAYERS:
            h = captured[li][0, :nvalid]
            feats[li].append(torch.cat([h.mean(0), h.std(0)]).numpy().astype(np.float32))
        captured.clear()
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            log(f"  {i+1}/{len(sub)} in {el:.0f}s ({el/(i+1)*1000:.0f} ms/file)")
for h in hooks:
    h.remove()

out = {f"layer{li}": np.stack(v) for li, v in feats.items()}
p = PROJECT_ROOT / "artifacts" / task / "preprocess" / "phi_layers_all16.npz"
np.savez_compressed(p, ids=np.array(sub.utterance_id.tolist()),
                    split=np.array(sub.split.tolist()), **out)
log(f"multilayer: saved {p.name} with layers {list(out)} each {out[f'layer{LAYERS[0]}'].shape}")
