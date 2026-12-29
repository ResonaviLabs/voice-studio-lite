"""Build Lite's AstraF0 0.1.0 from the pinned MIT source checkout.

Dev only: use the CPU converter environment and torchaudio matching torch.
python tools/export_astraf0.py <path to KdaiP/AstraF0 checkout>
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import onnx
import torch
import torch.nn as nn

REV = "f1b4d62dc9e71cae825133b83aad1dfa58d81478"
WEIGHT_SHA = "439ea8a8d2b98ae8b58ac2ea72cbe0ece6b260b7a388293943bd68bd4edbf3c1"
DEST = Path(__file__).resolve().parents[1] / "assets" / "pitch" / "astraf0"


class Norm(nn.Module):
    """Decompose aten::rms_norm for ONNX opset 17."""
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.eps = source.eps or torch.finfo(torch.float32).eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


class Estimator(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.model = original
        for layer in list(original.network.modules()):
            if isinstance(getattr(layer, "norm", None), nn.RMSNorm):
                layer.norm = Norm(layer.norm)

    def forward(self, magnitude):
        mel = (magnitude @ self.model.mel.filters).transpose(1, 2).clamp_min(1e-5).log()
        logits = self.model.network(mel)
        # Equivalent to AstraF0._decode, avoiding unsupported aten::exp2.
        prob = logits.sigmoid()
        confidence, peak = prob.max(dim=-1)
        idx = peak[..., None] + self.model.offsets
        bins = idx.clamp(0, 359)
        w = prob.gather(-1, bins) * (idx == bins)
        cents = (w*self.model.cents[bins]).sum(-1) / w.sum(-1).clamp_min(1e-8)
        hz = 10 * torch.pow(2., cents/1200.)
        return torch.stack([hz, confidence], dim=-1)


def export(checkout):
    weights = checkout / "astraf0" / "astraf0.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHT_SHA:
        raise ValueError("Unexpected AstraF0 checkpoint")
    sys.path.insert(0, str(checkout))
    from astraf0 import AstraF0
    model = Estimator(AstraF0()).eval()
    DEST.mkdir(exist_ok=True, parents=True)
    path = DEST / "astraf0.onnx"
    torch.onnx.export(model, (torch.ones(1, 39, 513),), str(path), opset_version=17,
                      dynamo=False, input_names=["magnitude"], output_names=["pitch"],
                      dynamic_axes={"magnitude": {1:"frames"}, "pitch": {1:"frames"}})
    net = onnx.load(str(path))
    onnx.checker.check_model(net)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    shutil.copyfile(checkout/"LICENSE", DEST/"LICENSE")
    manifest = dict(model="AstraF0", version="0.1.0", source="https://github.com/KdaiP/AstraF0",
                    revision=REV, license="MIT", original_weights_sha256=WEIGHT_SHA,
                    file=path.name, sha256=digest, opset=17, sample_rate=16000, hop=160,
                    frontend="1024-point centered Hann STFT magnitude in NumPy",
                    output="Hz and confidence per frame, no period refinement")
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print("Exported", path.name, path.stat().st_size, digest)


if __name__ == "__main__":
    export(Path(sys.argv[1]).resolve())
