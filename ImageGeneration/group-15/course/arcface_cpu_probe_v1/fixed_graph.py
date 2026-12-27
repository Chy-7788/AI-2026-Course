"""Bounded reader and frozen PyTorch runner for one pinned six-op ONNX graph.

No generic converter, optional dependencies, downloads, precision change or CUDA.
Only the fixed SHA/opset/node inventory below is accepted.
"""
import collections
import hashlib
import math
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODEL_SHA = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
EXPECTED_OPS = dict(Conv=49, PRelu=34, Add=12, Flatten=1, Gemm=1, BatchNormalization=1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def varint(data, position):
    value = 0
    for shift in range(0, 70, 7):
        require(position < len(data), "Truncated protobuf varint")
        byte = data[position]; position += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, position
    raise ValueError("Oversized protobuf varint")


def fields(data):
    position = 0
    while position < len(data):
        tag, position = varint(data, position)
        number, wire = tag >> 3, tag & 7
        require(number > 0, "Invalid protobuf field")
        if wire == 0:
            value, position = varint(data, position)
        elif wire in (1, 5):
            length = 8 if wire == 1 else 4
            require(position + length <= len(data), "Truncated fixed field")
            value = data[position:position + length]; position += length
        elif wire == 2:
            length, position = varint(data, position)
            require(length <= 13616099 and position + length <= len(data), "Out-of-bounds protobuf payload")
            value = data[position:position + length]; position += length
        else:
            raise ValueError("Unsupported protobuf wire type")
        yield number, wire, value


def packed_ints(data):
    result, position = [], 0
    while position < len(data):
        value, position = varint(data, position); result.append(value)
    return result


def attribute(data):
    document = list(fields(data))
    name = next(value.decode() for number, _, value in document if number == 1)
    kind = next(value for number, _, value in document if number == 20)
    if kind == 1:
        value = next(struct.unpack("<f", value)[0] for number, wire, value in document if number == 2 and wire == 5)
    elif kind == 2:
        value = next(value for number, _, value in document if number == 3)
    elif kind == 3:
        value = next(value.decode() for number, _, value in document if number == 4)
    elif kind == 7:
        value = []
        for number, wire, item in document:
            if number == 8:
                value.extend(packed_ints(item) if wire == 2 else [item])
    else:
        raise ValueError("Unsupported fixed graph attribute: " + str((name, kind)))
    return name, value


def parse(path):
    data = path.read_bytes()
    require(len(data) == 13616099 and hashlib.sha256(data).hexdigest() == MODEL_SHA, "Only pinned InsightFace ONNX accepted")
    model = list(fields(data))
    require(next(v for n, _, v in model if n == 1) == 6, "Unexpected ONNX IR")
    opsets = [dict((n, v) for n, _, v in fields(value)) for number, _, value in model if number == 8]
    require(len(opsets) == 1 and opsets[0].get(2) == 11 and opsets[0].get(1, b"") == b"", "Unexpected ONNX opset/domain")
    graph = next(value for number, _, value in model if number == 7)
    nodes, tensors, inputs, outputs = [], {}, [], []
    for number, _, value in fields(graph):
        if number == 1:
            item = list(fields(value)); attrs = dict(attribute(v) for n, _, v in item if n == 5)
            node = dict(inputs=[v.decode() for n, _, v in item if n == 1], outputs=[v.decode() for n, _, v in item if n == 2],
                name=next((v.decode() for n, _, v in item if n == 3), ""), op=next(v.decode() for n, _, v in item if n == 4), attrs=attrs)
            require(all(v == b"" for n, _, v in item if n == 7) and len(node["outputs"]) == 1, "Unexpected node domain/output")
            nodes.append(node)
        elif number == 5:
            item = list(fields(value)); dims = []
            for n, wire, v in item:
                if n == 1:
                    dims.extend(packed_ints(v) if wire == 2 else [v])
            name = next(v.decode() for n, _, v in item if n == 8)
            dtype = next(v for n, _, v in item if n == 2)
            raw = next(v for n, _, v in item if n == 9)
            require(dtype == 1 and name not in tensors and dims and all(0 < d <= 4000000 for d in dims)
                and len(raw) == 4 * math.prod(dims) and not any(n in (13, 14) for n, _, _ in item), "Invalid/nonembedded FP32 initializer")
            tensors[name] = dict(array=np.frombuffer(raw, dtype="<f4").copy().reshape(dims),
                                 dims=dims, raw_sha256=hashlib.sha256(raw).hexdigest())
        elif number in (11, 12):
            name = next(v.decode() for n, _, v in fields(value) if n == 1)
            (inputs if number == 11 else outputs).append(name)
    require(len(nodes) == 98 and dict(collections.Counter(n["op"] for n in nodes)) == EXPECTED_OPS
        and len(tensors) == 138 and inputs == ["input.1"] and outputs == ["516"], "Fixed graph inventory differs")
    available = set(tensors) | set(inputs)
    for node in nodes:
        require(set(node["inputs"]) <= available, "Graph has unresolved input")
        require(node["outputs"][0] not in available, "Repeated graph value")
        available.add(node["outputs"][0])
    require(outputs[0] in available, "Missing graph output")
    return nodes, tensors, inputs[0], outputs[0]


class FrozenArcFaceGraph(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.nodes, tensors, self.input_name, self.output_name = parse(path)
        self.names = list(tensors)
        self.weights = nn.ParameterList(nn.Parameter(torch.from_numpy(tensors[name]["array"]), requires_grad=False)
                                       for name in self.names)
        self.initializers = [dict(name=name, dims=tensors[name]["dims"], raw_sha256=tensors[name]["raw_sha256"])
                             for name in self.names]
        self.eval().requires_grad_(False)
        require(all(hashlib.sha256(p.detach().numpy().tobytes()).hexdigest() == item["raw_sha256"]
                    for p, item in zip(self.weights, self.initializers)), "PyTorch initializer bytes differ from ONNX raw bytes")

    def forward(self, value):
        require(value.device.type == "cpu" and value.dtype == torch.float32 and value.shape == (1, 3, 112, 112)
                and bool(torch.isfinite(value).all()), "Only finite FP32 batch1 CPU NCHW112")
        env = dict(zip(self.names, self.weights)); env[self.input_name] = value
        for node in self.nodes:
            x = [env[name] for name in node["inputs"]]; a = node["attrs"]; op = node["op"]
            if op == "Conv":
                require(set(a) <= {"dilations", "group", "kernel_shape", "pads", "strides", "auto_pad"}
                        and a.get("auto_pad", "NOTSET") == "NOTSET", "Unsupported Conv attribute")
                pads = a.get("pads", [0, 0, 0, 0])
                require(pads[:2] == pads[2:], "Asymmetric fixed Conv padding not supported")
                y = F.conv2d(x[0], x[1], x[2] if len(x) == 3 else None, stride=a.get("strides", [1, 1]),
                    padding=pads[:2], dilation=a.get("dilations", [1, 1]), groups=a.get("group", 1))
            elif op == "PRelu":
                require(not a and len(x) == 2, "Unexpected PRelu")
                y = F.prelu(x[0], x[1].reshape(-1))
            elif op == "Add":
                require(not a and len(x) == 2 and x[0].shape == x[1].shape, "Unexpected Add")
                y = x[0] + x[1]
            elif op == "Flatten":
                require(a.get("axis", 1) == 1 and set(a) <= {"axis"}, "Unexpected Flatten")
                y = x[0].flatten(1)
            elif op == "Gemm":
                require(a.get("transA", 0) == 0 and a.get("transB", 0) == 1
                    and a.get("alpha", 1) == a.get("beta", 1) == 1, "Unexpected Gemm semantics")
                y = F.linear(x[0], x[1], x[2])
            elif op == "BatchNormalization":
                require(len(x) == 5 and set(a) <= {"epsilon", "momentum"}, "Unexpected BN")
                y = F.batch_norm(x[0], x[3], x[4], x[1], x[2], training=False,
                                 momentum=a.get("momentum", .9), eps=a.get("epsilon", 1e-5))
            else:
                raise ValueError("Unknown fixed op: " + op)
            env[node["outputs"][0]] = y
        result = env[self.output_name]
        require(result.shape == (1, 512) and bool(torch.isfinite(result).all()), "Invalid raw output")
        return result

    def fingerprint(self):
        digest = hashlib.sha256()
        for name, parameter in zip(self.names, self.weights):
            digest.update(name.encode()); digest.update(parameter.detach().numpy().tobytes())
        return digest.hexdigest()
