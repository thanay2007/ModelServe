"""ONNX inspection, execution and isolation. One process per resident uploaded graph."""

import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import psutil

THREADS = int(os.getenv("ORT_THREADS", "1"))
DEVICE = int(os.getenv("CUDA_DEVICE", "0"))
PROVIDER = os.getenv("PROVIDER", "CPU").upper()
if PROVIDER == "CUDA" and "CUDAExecutionProvider" not in ort.get_available_providers():
    PROVIDER = "CPU"
MIB = 1024**2
OPS = set(
    "Add Sub Mul Div MatMul Gemm Conv Relu Sigmoid Tanh Softmax MaxPool AveragePool GlobalAveragePool Flatten Reshape BatchNormalization Identity Transpose Squeeze Unsqueeze Constant Concat Clip".split()
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(data, trusted=True, provider=PROVIDER):
    before = psutil.Process().memory_info().rss if trusted else 0
    start = time.perf_counter()
    graph = onnx.load_model_from_string(data)
    g = graph.graph
    if len(g.input) != 1 or len(g.output) != 1 or not g.node:
        raise ValueError("Expected one input, one output and a nonempty graph")
    if any(i.external_data for i in g.initializer) or graph.functions or g.sparse_initializer:
        raise ValueError("External data, local functions and sparse weights are unsupported")
    if not trusted and (
        len(g.node) > 256 or any(n.domain not in ("", "ai.onnx") or n.op_type not in OPS for n in g.node)
    ):
        raise ValueError("Unsupported operator or graph exceeds 256 nodes")
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    quantized = any(n.op_type == "DynamicQuantizeLinear" for n in g.node)
    if provider == "CUDA" and trusted and not quantized:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = ["CUDAExecutionProvider"]
        if providers[0] not in ort.get_available_providers():
            raise ValueError("CUDA unavailable. Install GPU dependencies or select CPU.")
    provider_options = [{"device_id": str(DEVICE)}] if providers[0] == "CUDAExecutionProvider" else [{}]
    session = ort.InferenceSession(data, options, providers=providers, provider_options=provider_options)
    session.disable_fallback()
    if session.get_providers()[0] != providers[0]:
        raise ValueError("Requested execution provider unavailable")
    x = session.get_inputs()[0]
    y = session.get_outputs()[0]
    encoder = trusted and x.name == "tokens" and x.type == "tensor(int64)" and len(x.shape) == 2
    shape = [128] if encoder else x.shape[1:]
    if (
        (x.type != "tensor(float)" and not encoder)
        or y.type != "tensor(float)"
        or len(x.shape) not in (2, 4)
        or len(y.shape) != 2
    ):
        raise ValueError("Require float32 [N,F] or [N,C,H,W] input and [N,K] output")
    if (
        any(not isinstance(d, int) or d < 1 for d in [*shape, y.shape[1]])
        or math.prod(shape) > 200000
        or y.shape[1] > 4096
    ):
        raise ValueError("Invalid feature dimensions or exceeding element limit")
    fixed = any(isinstance(dim, int) for dim in (x.shape[0], y.shape[0]))
    if any(isinstance(dim, int) and dim != 1 for dim in (x.shape[0], y.shape[0])):
        raise ValueError("Batch dimension must be dynamic or one")
    loaded = time.perf_counter()
    cap = 1 if fixed else (8 if encoder or len(data) > 5 * MIB else 32)
    for b in (1, min(2, cap), cap):
        values = np.random.default_rng(0).random((b, *shape), dtype=np.float32)
        if encoder:
            values = (values * 1000 + 1).astype(np.int64)
        result = session.run(None, {x.name: values})[0]
        if result.shape != (b, y.shape[1]) or not np.isfinite(result).all():
            raise ValueError("Unexpected output shape or nonfinite output")
        if b == 2:
            for i in range(2):
                single = session.run(None, {x.name: values[i : i + 1]})[0]
                if not np.allclose(
                    single[0], result[i], atol=0.03 if trusted else 1e-5, rtol=0.01 if trusted else 1e-4
                ):
                    raise ValueError("Graph mixes batch members")
    report = dict(
        checksum=digest(data),
        size=len(data),
        input=x.name,
        shape=shape,
        output=y.name,
        outputs=y.shape[1],
        dtype="int64" if encoder else "float32",
        max_batch=cap,
        provider=providers[0].replace("ExecutionProvider", ""),
        threads=THREADS,
        load_ms=1000 * (loaded - start),
        warm_ms=1000 * (time.perf_counter() - loaded),
        rss_delta=max(0, psutil.Process().memory_info().rss - before) if trusted else 0,
        nodes=len(g.node),
        parameters=sum(math.prod(t.dims) for t in g.initializer),
    )
    return session, report


def child(conn, data):
    try:
        # The upload worker only needs its pipe and embedded graph.
        for key in list(os.environ):
            if key.upper() not in {
                "SYSTEMROOT",
                "WINDIR",
                "TEMP",
                "TMP",
                "PATH",
                "LANG",
                "LD_LIBRARY_PATH",
            }:
                del os.environ[key]
        if os.name == "posix":
            import resource

            limit = psutil.Process().memory_info().vms + 768 * MIB
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))  # type: ignore[attr-defined]
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # type: ignore[attr-defined]
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # type: ignore[attr-defined]
            if sys.platform == "linux":
                load(Path("models/iris.onnx").read_bytes(), provider="CPU")
                restrict_upload()
        session, info = load(data, False)
        conn.send_bytes(json.dumps(info).encode())
        while True:
            values = np.load(io.BytesIO(conn.recv_bytes()), allow_pickle=False)
            result = session.run(None, {info["input"]: values})[0]
            conn.send_bytes(result.tobytes())
    except EOFError:
        pass
    except Exception as exc:
        conn.send_bytes(json.dumps({"error": str(exc)[:240]}).encode())


class Isolated:
    def __init__(self, data):
        ctx = mp.get_context("spawn")
        self.conn, other = ctx.Pipe()
        self.proc = ctx.Process(target=child, args=(other, data), daemon=True)
        self.lock = threading.Lock()
        self.proc.start()
        other.close()
        try:
            self.info = json.loads(self.read(20, 8192))
            if "error" in self.info:
                raise ValueError(self.info["error"])
            self.info["worker_rss"] = psutil.Process(self.proc.pid).memory_info().rss
        except BaseException:
            self.close()
            raise

    def read(self, seconds, size):
        end = time.monotonic() + seconds
        while not self.conn.poll(0.025):
            if (
                time.monotonic() > end
                or not self.proc.is_alive()
                or psutil.Process(self.proc.pid).memory_info().rss > 768 * MIB
            ):
                self.close()
                raise ValueError("Upload worker exceeded time or memory limit")
        return self.conn.recv_bytes(size)

    def run(self, _, feed):
        values = next(iter(feed.values()))
        stream = io.BytesIO()
        np.save(stream, values, allow_pickle=False)
        with self.lock:
            self.conn.send_bytes(stream.getvalue())
            output = self.read(4, 1024 * 1024)
        return [np.frombuffer(output, dtype=np.float32).reshape(len(values), self.info["outputs"])]

    def close(self):
        self.conn.close()
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join(timeout=1)


def restrict_upload():
    """Deny filesystem and network access after imports using Linux seccomp."""
    import ctypes
    import errno

    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    context = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("Could not initialize upload isolation")
    try:
        blocked = (
            "socket socketpair connect bind listen accept accept4 execve execveat ptrace "
            "process_vm_readv process_vm_writev open openat openat2 creat unlink unlinkat "
            "rename renameat renameat2 link linkat symlink symlinkat truncate mkdir mkdirat "
            "rmdir chmod fchmodat mount io_uring_setup"
        )
        for name in blocked.split():
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(context, 0x00050000 | errno.EPERM, number, 0):
                raise RuntimeError("Could not configure upload isolation")
        if lib.seccomp_attr_set(context, 4, 1) or lib.seccomp_load(context):  # TSYNC
            raise RuntimeError("Could not apply upload isolation")
    finally:
        lib.seccomp_release(context)


def inspect(data, trusted=False):
    if trusted:
        return load(data)[1]
    start = time.perf_counter()
    worker = Isolated(data)
    worker.info["load_ms"] = max(
        worker.info["load_ms"], 1000 * (time.perf_counter() - start) - worker.info["warm_ms"]
    )
    worker.close()
    return worker.info


def read_model(model):
    data = Path(model["path"]).read_bytes()
    if digest(data) != model["checksum"]:
        raise ValueError("Artifact checksum mismatch")
    return data


def session_key(m):
    if m.get("provider") == "CUDA":
        return f"cuda:{DEVICE}:" + m["checksum"]
    return m["checksum"] if m.get("trusted") else "isolated:" + m["checksum"]


def footprint(m):
    return max(m["size"] * 3, m.get("worker_rss", 0), m["rss_delta"], 4 * MIB)


class Sessions:
    def __init__(self):
        self.entries: OrderedDict = OrderedDict()
        self.lock = threading.RLock()
        self.evictions = 0

    def remove(self, key):
        session = self.entries.pop(key)[0]
        if isinstance(session, Isolated):
            session.close()
        self.evictions += 1

    @contextmanager
    def acquire(self, m, budget):
        key = session_key(m)
        with self.lock:
            if (
                key in self.entries
                and isinstance(self.entries[key][0], Isolated)
                and not self.entries[key][0].proc.is_alive()
            ):
                self.remove(key)
            if key not in self.entries:
                size = footprint(m)
                while size + sum(v[2] for v in self.entries.values()) > budget:
                    idle = next((k for k, v in self.entries.items() if not v[1]), None)
                    if idle is None:
                        raise MemoryError("No room for another resident session")
                    self.remove(idle)
                data = read_model(m)
                session = load(data, provider=m["provider"])[0] if m.get("trusted") else Isolated(data)
                self.entries[key] = [session, 0, size]
            self.entries.move_to_end(key)
            entry = self.entries[key]
            entry[1] += 1
        try:
            yield entry[0]
        finally:
            with self.lock:
                entry[1] -= 1

    def close(self):
        with self.lock:
            for key in list(self.entries):
                self.remove(key)
