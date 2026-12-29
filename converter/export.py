"""CPU-only subprocess for Lite's RVC v2 encoder + decoder. See NOTICE.md."""

import json
import math
from pathlib import Path
import sys
import warnings

# Python -I omits the script directory. Only load the converter's vendored RVC package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from rvc.models import SynthesizerTrnMs768NSFsid


def load_voice(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or not isinstance(data.get("weight"), dict):
        raise ValueError("RVC 추론용 .pth 파일을 선택하세요. 학습 체크포인트는 열 수 없습니다.")
    cfg = list(data.get("config", []))
    if len(cfg) != 18 or data.get("version") != "v2" or data.get("f0", 1) != 1:
        raise ValueError("F0를 사용하는 RVC v2 추론 모델만 지원합니다.")
    cfg[-1] = {"32k": 32000, "48k": 48000}.get(cfg[-1], cfg[-1])
    if (cfg[-1] not in (32000, 48000) or cfg[2] != 192 or not isinstance(cfg[12], (tuple, list))
            or not all(type(n) is int and n > 0 for n in cfg[12])
            or math.prod(cfg[12]) * 100 != cfg[-1]):
        raise ValueError("표준 32/48 kHz RVC v2 디코더가 필요합니다.")
    weights = data["weight"]
    cfg[-3] = weights["emb_g.weight"].shape[0]
    net = SynthesizerTrnMs768NSFsid(*cfg, is_half=False)
    del net.enc_q
    result = net.load_state_dict(weights, strict=False)
    if result.missing_keys:
        raise ValueError(f"RVC 모델에 필요한 가중치가 없습니다. {result.missing_keys[0]}")
    net.remove_weight_norm()
    return net.float().eval().requires_grad_(False), cfg[-1]


class Encoder(torch.nn.Module):
    """enc_p + flow of SynthesizerTrnMs768NSFsid.infer, speaker 0, with the z noise as an input."""

    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, phone, pitch, noise):
        g = self.net_g.emb_g(torch.zeros(1, dtype=torch.long)).unsqueeze(-1)
        lengths = torch.full((1,), phone.shape[1], dtype=torch.long)
        m_p, logs_p, x_mask = self.net_g.enc_p(phone, pitch, lengths)
        z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
        return self.net_g.flow(z_p, x_mask, g=g, reverse=True)


class Decoder(torch.nn.Module):
    """GeneratorNSF without its sine generator: the app passes the excitation in. SineGen's float32 phase drifts
    over long inputs, and built outside it is float64 and exact; it also keeps random ops out of the model."""

    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, z, sine):
        dec = self.net_g.dec
        g = self.net_g.emb_g(torch.zeros(1, dtype=torch.long, device=z.device)).unsqueeze(-1)
        har_source = dec.m_source.l_tanh(dec.m_source.l_linear(sine)).transpose(1, 2)
        x = dec.conv_pre(z) + dec.cond(g)
        for i, (ups, noise_convs) in enumerate(zip(dec.ups, dec.noise_convs)):
            x = F.leaky_relu(x, dec.lrelu_slope)
            x = ups(x) + noise_convs(har_source)
            xs = None
            for j in range(i * dec.num_kernels, (i + 1) * dec.num_kernels):
                xs = dec.resblocks[j](x) if xs is None else xs + dec.resblocks[j](x)
            x = xs / dec.num_kernels
        return torch.tanh(dec.conv_post(F.leaky_relu(x)))


def traceable_attention():
    """RVC's relative-position attention turns lengths into Python ints (int(), max()), which tracing freezes to the
    example's length: the exported encoder then fails on any other length. These versions keep every length a traced
    size. They assume length > window_size + 1 (12 frames, 0.12 s), true for any real input."""
    from rvc.attentions import MultiHeadAttention

    def get_relative_embeddings(self, relative_embeddings, length):
        pad = length - (self.window_size + 1)
        return F.pad(relative_embeddings, [0, 0, pad, pad, 0, 0])[:, : 2 * length - 1]

    def relative_to_absolute(self, x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, [0, 1, 0, 0, 0, 0, 0, 0]).reshape(batch, heads, length * 2 * length)
        x = F.pad(x, [0, length - 1, 0, 0, 0, 0])
        return x.reshape(batch, heads, length + 1, 2 * length - 1)[:, :, :length, length - 1:]

    def absolute_to_relative(self, x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, [0, length - 1, 0, 0, 0, 0, 0, 0]).reshape(batch, heads, length * length + length * (length - 1))
        x = F.pad(x, [length, 0, 0, 0, 0, 0])
        return x.reshape(batch, heads, length, 2 * length)[:, :, :, 1:]

    MultiHeadAttention._get_relative_embeddings = get_relative_embeddings
    MultiHeadAttention._relative_position_to_absolute_position = relative_to_absolute
    MultiHeadAttention._absolute_position_to_relative_position = absolute_to_relative


def export(model, path, feeds, other, output, axes):
    torch.onnx.export(
        model, tuple(feeds.values()), str(path),
        input_names=list(feeds), output_names=[output], opset_version=17,
        dynamic_axes=axes, dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    for inputs in (feeds, other):
        expected = model(**inputs).numpy()
        got = session.run([output], {k: t.numpy() for k, t in inputs.items()})[0]
        if expected.shape != got.shape:
            raise RuntimeError(f"{path.name} 출력 크기 불일치")
        err = np.max(np.abs(got - expected)) / (np.max(np.abs(expected)) + 1e-9)
        if not np.isfinite(err) or err > 1e-3:
            raise RuntimeError(f"{path.name} ONNX 검증 실패 ({err:.2e})")
        print(f"{path.name} {got.shape} · 최대 오차 / 피크 {err:.2e}", flush=True)


@torch.no_grad()
def convert(path, out):
    torch.manual_seed(0)
    torch.set_num_threads(2)
    net, rate = load_voice(path)
    traceable_attention()

    def features(t):
        return dict(phone=torch.randn(1, t, 768), pitch=torch.randint(1, 255, (1, t)),
                    noise=torch.randn(1, 192, t))

    def excitation(t):
        return dict(z=torch.randn(1, 192, t), sine=torch.randn(1, t * (rate // 100), 1) * 0.1)

    # Check two lengths to catch an export that freezes any frame count to the example.
    export(Encoder(net).eval(), out / "voice.enc.onnx", features(64), features(37), "z",
           {"phone": {1: "T"}, "pitch": {1: "T"}, "noise": {2: "T"}, "z": {2: "T"}})
    export(Decoder(net).eval(), out / "voice.dec.onnx", excitation(64), excitation(19), "audio",
           {"z": {2: "n"}, "sine": {1: "samples"}, "audio": {2: "samples"}})
    info = {"format_version": 1, "sample_rate": rate, "hop_length": rate // 100}
    (out / "model.json").write_text(json.dumps(info), encoding="utf-8")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Constant folding - Only steps=1")
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning, module="rvc.attentions")
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
