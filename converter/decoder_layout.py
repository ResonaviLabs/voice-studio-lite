"""Create a CPU-only layout candidate from Lite's exported voice.dec.onnx.

Run with the converter Python: decoder_layout.py SOURCE.onnx DESTINATION.onnx
The public tensor shapes stay unchanged. A singleton spatial axis lets ONNX
Runtime select blocked CPU convolutions on supported processors. Never save
the session's hardware-specific optimized graph or overwrite the input.
"""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort


def require(condition, detail):
    if not condition:
        raise ValueError(f"Lite 디코더 변환을 중단했습니다. {detail}")


def lift_conv(node):
    """Map kernel [k], stride [s], padding [l,r] to [1,k], [1,s], [0,l,0,r]."""
    stride = 1
    for attr in node.attribute:
        key = attr.name
        if key == "pads":
            left, right = attr.ints
            attr.ints[:] = [0, left, 0, right]
        elif key in ("strides", "kernel_shape", "dilations", "output_padding"):
            require(len(attr.ints) == 1, "1차원 합성곱만 지원합니다.")
            if key == "strides":
                stride = attr.ints[0]
            attr.ints.insert(0, 0 if key == "output_padding" else 1)
        else:
            require(key == "group" or (key == "auto_pad" and attr.s == b"NOTSET"),
                    f"지원하지 않는 합성곱 속성 {key}")
    return stride


def lift_decoder(model):
    """Transform a private in-memory copy and return its samples per latent frame."""
    graph = model.graph
    require([(op.domain, op.version) for op in model.opset_import] == [("", 17)] and
            not model.functions and not graph.sparse_initializer, "Lite의 opset 17 모델이 필요합니다.")
    signature = {"z": [1, 192, "n"], "sine": [1, "samples", 1], "audio": [1, 1, "samples"]}
    require({x.name for x in graph.input} == {"z", "sine"} and
            [y.name for y in graph.output] == ["audio"], "디코더 입출력 이름이 다릅니다.")
    for value in (*graph.input, *graph.output):
        tensor = value.type.tensor_type
        dims = [d.dim_param or d.dim_value for d in tensor.shape.dim]
        require(tensor.elem_type == TensorProto.FLOAT and dims == signature[value.name],
                f"{value.name} 형식 또는 크기가 다릅니다.")

    nodes = list(graph.node)
    require(all(not n.domain and len(n.output) == 1 for n in nodes), "지원하지 않는 연산자입니다.")
    # The excitation's [batch, samples, 1] linear projection stays in 3D.
    front = [n for n in nodes if n.op_type != "Identity"][:4]
    require([n.op_type for n in front] == ["MatMul", "Add", "Tanh", "Transpose"] and
            front[0].input[0] == "sine" and all(a.output[0] in b.input for a, b in zip(front, front[1:]))
            and nodes[-1].op_type == "Tanh" and nodes[-1].output[0] == "audio",
            "NSF 디코더 구조가 다릅니다.")
    excite = front[-1].output[0]
    boundary = {"z": "lite_z4", excite: "lite_sine4"}
    axis = "lite_axis2"
    lifted = set()
    for weight in graph.initializer:
        require(weight.data_location != TensorProto.EXTERNAL, "외부 가중치는 지원하지 않습니다.")
        if len(weight.dims) == 3:  # Conv weights and the fixed speaker embedding
            weight.dims.insert(2, 1)
            lifted.add(weight.name)
    graph.initializer.append(helper.make_tensor(axis, TensorProto.INT64, [1], [2]))
    del graph.value_info[:]  # rank hints are stale, shape inference checks them again below
    del graph.node[:]
    hop = 1
    inputs = set()
    front_outputs = {n.output[0] for n in front}
    for n in nodes:
        op = n.op_type
        if op in ("Conv", "ConvTranspose"):
            src = n.input[0]
            if src in boundary:
                if src not in inputs:
                    graph.node.append(helper.make_node("Unsqueeze", [src, axis], [boundary[src]]))
                    inputs.add(src)
                    lifted.add(boundary[src])
                n.input[0] = boundary[src]
            require(n.input[0] in lifted and n.input[1] in lifted, "합성곱 입력을 확인할 수 없습니다.")
            stride = lift_conv(n)
            if op == "ConvTranspose":
                hop *= stride
            lifted.add(n.output[0])
        elif op == "Identity":
            if n.input[0] in lifted:
                lifted.add(n.output[0])
        elif op == "Constant":
            value = helper.get_attribute_value(n.attribute[0])
            require(isinstance(value, TensorProto) and not value.dims and
                    value.data_location != TensorProto.EXTERNAL, "스칼라 상수가 필요합니다.")
        elif n.output[0] not in front_outputs:
            require(op in ("Add", "Div", "LeakyRelu", "Tanh") and n.input[0] in lifted and
                    (op != "Add" or n.input[1] in lifted), f"지원하지 않는 디코더 구조 {op}")
            lifted.add(n.output[0])
        if n.output[0] == "audio":
            n.output[0] = "lite_audio4"
        graph.node.append(n)
    require(inputs == set(boundary) and hop in (320, 480), "32/48 kHz NSF 입력이 필요합니다.")
    graph.node.append(helper.make_node("Squeeze", ["lite_audio4", axis], ["audio"]))
    onnx.checker.check_model(model, full_check=True)
    return hop


def verify(original, candidate, hop):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    rng = np.random.default_rng(723)
    feeds = {n: {"z": rng.standard_normal((1, 192, n), dtype=np.float32),
                 "sine": rng.standard_normal((1, n * hop, 1), dtype=np.float32) * 0.1}
             for n in (7, 19)}

    def run(data):
        # Release the first CPU session before allocating the second set of packed weights.
        session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
        return {n: session.run(["audio"], inputs)[0] for n, inputs in feeds.items()}

    baseline = run(original)
    for n, actual in run(candidate).items():
        expected = baseline[n]
        require(actual.shape == expected.shape == (1, 1, n * hop), f"{n}프레임 출력 길이 불일치")
        peak = float(np.max(np.abs(expected)))
        delta = float(np.max(np.abs(actual - expected)))
        require(np.isfinite(peak) and np.isfinite(delta) and delta <= 1e-6 + 1e-4 * peak,
                f"{n}프레임 출력 오차가 큽니다. {delta:.2e}")
        print(f"{hop * 100} Hz · {n}프레임 · 최대 절대 오차 {delta:.2e} · 피크 {peak:.2e}", flush=True)


def convert(source, destination):
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    require(not destination.is_symlink() and (not destination.exists() or
            (destination.is_file() and not destination.samefile(source))), "원본과 다른 출력 파일을 지정하세요.")
    original = source.read_bytes()
    model = onnx.load_from_string(original)
    onnx.checker.check_model(model)
    hop = lift_decoder(model)
    candidate = model.SerializeToString()
    del model
    verify(original, candidate, hop)
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".onnx.tmp")
    try:
        with tmp:
            tmp.write(candidate)
        os.replace(tmp.name, destination)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        convert(args.source, args.destination)
    except Exception as error:
        parser.exit(1, f"{error}\n")
