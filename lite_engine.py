"""RVC sessions and a repeatable, microphone-free device comparison."""
import hashlib
import json
import os
import platform
import statistics
import time

import numpy as np

from adapters import adapters

STAGES = {"hubert": "발음", "rmvpe": "피치", "enc": "인코더", "dec": "합성"}
CPU = "CPUExecutionProvider"
DML = "DmlExecutionProvider"
THREADS = min(8, max(1, (os.cpu_count() or 4) - 2))


def available_cpus():
    count = os.cpu_count() or 4
    if os.name == "nt":
        import ctypes as c
        process, system = c.c_size_t(), c.c_size_t()
        if c.windll.kernel32.GetProcessAffinityMask(c.c_void_p(-1), c.byref(process), c.byref(system)):
            count = min(count, process.value.bit_count())
    return max(1, count)


def cpu_threads(economy=False):
    # Two or four logical processors cannot afford the usual two-thread reserve.
    n = available_cpus()
    if economy:
        return min(8, n if n <= 4 else max(4, n - 2))
    return min(n, THREADS)


def probe_audio(samples):
    t = np.arange(samples, dtype=np.float64) / 48000
    phase = 2 * np.pi * (164*t + 7*t*t)
    return (0.15*np.sin(phase) + 0.045*np.sin(2*phase) + 0.02*np.sin(3*phase)).astype("f")


def session(path, feeds, device, *, threads=None):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = threads or cpu_threads()
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    dims = {"audio": ("samples", 1), "sine": ("samples", 1), "phone": ("T", 1), "z": ("n", 2)}
    for key, (symbol, axis) in dims.items():
        if key in feeds:
            opts.add_free_dimension_override_by_name(symbol, feeds[key].shape[axis])
    providers = [CPU]
    if device is not None:
        if DML not in ort.get_available_providers():
            raise RuntimeError("DirectML을 사용할 수 없어요.")
        providers.insert(0, (DML, {"device_id": device}))
    model = ort.InferenceSession(str(path), opts, providers=providers)
    model.disable_fallback()
    if device is not None and DML not in model.get_providers():
        raise RuntimeError("DirectML 장치를 열지 못했어요.")
    return model


def measure(model, feeds):
    times = []
    for i in range(5):
        start = time.perf_counter()
        out = model.run(None, feeds)[0]
        if i:
            times.append((time.perf_counter()-start)*1000)
        if not np.isfinite(out).all():
            raise FloatingPointError("유효하지 않은 변환 값")
    return out, round(statistics.median(times), 2)


def relative_error(ref, out):
    if ref.shape != out.shape or not np.isfinite(out).all():
        return float("inf")
    diff = np.mean(np.square(ref-out), dtype=np.float64)
    scale = np.mean(np.square(ref), dtype=np.float64)
    return float(np.sqrt(diff/max(scale, 1e-10)))


class Router:
    def __init__(self, paths, mode, cache, block_ms, fresh, progress, *, decoder_context=None):
        import onnxruntime as ort
        self.paths, self.progress = paths, progress
        self.stages = {**STAGES, "astraf0": "AstraF0"}
        self.options = {None: "CPU"}
        self.economy = mode == "eco"
        self.threads = cpu_threads(self.economy)
        if mode not in ("cpu", "eco"):
            for gpu in adapters():
                if mode == "auto" or mode == str(gpu.index):
                    self.options[gpu.index] = f"GPU {gpu.index} · {gpu.name}"
        self.routes, self.sessions, self.stats = {}, {}, {}
        self._short = self._short_device = None
        self.force = mode not in ("auto", "cpu", "eco")
        self.saved = {}
        meta = [("2", block_ms, ort.__version__, platform.version(), os.cpu_count(), mode),
                list(self.options.items()), [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths.values()]]
        if self.economy or self.threads != THREADS:
            meta.append(("cpu", self.threads, self.economy))
        if decoder_context is not None:
            meta.append(("decoder-context", decoder_context))
        key = hashlib.sha256(repr(meta).encode()).hexdigest()
        self.file = cache / "routes" / (key + ".json")
        if not fresh:
            try:
                routes = json.loads(self.file.read_text())["routes"]
                if all(routes[k] in self.options for k in paths) and routes.get("astraf0") is None:
                    self.saved = routes
            except (OSError, TypeError, ValueError, KeyError):
                pass

    def remember(self):
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps({"routes": {**self.saved, **self.routes}}))
        except OSError:
            pass

    def _open(self, stage, feeds, device):
        # In the CPU-only profile the decoder consumes exactly the tail and
        # the context required by the current formant shift. Keep its axes dynamic.
        if stage == "astraf0":
            # Leave cores free for the rest of the voice pipeline. The front
            # end and decoder stay on CPU even with DirectML for other stages.
            return session(self.paths[stage], feeds, None, threads=1)
        # A single CPU model handles both lengths. DirectML needs a fixed
        # shape for fast execution, so keep the original GPU route intact.
        dynamic = (self.economy and stage == "dec") or (stage == "hubert" and device is None)
        fixed = {} if dynamic else feeds
        return session(self.paths[stage], fixed, device, threads=self.threads)

    def prepare_short(self, frames):
        """Warm a single fixed-size DirectML graph before opening devices.

        Opening another DirectML session while a conversion is in progress can
        interrupt other providers in the process. Never load from the callback.
        CPU runs the existing dynamic-length session at both lengths.
        """
        device = self.routes["hubert"]
        if device is None or self._short is not None:
            return
        self.progress("GPU 스트리밍 발음 추출 준비 중")
        feeds = {"audio": probe_audio(frames * 160)[None]}
        short = self._open("hubert", feeds, device)
        for _ in range(2):
            y = short.run(None, feeds)[0]
            if (y.shape != (1, frames // 2 - 1, 768) or not np.isfinite(y).all()
                    or np.max(np.abs(y)) < 1e-6):
                raise ValueError("Invalid ContentVec warmup result")
        self._short_device = device
        self._short = short

    def content_ready(self, frames):
        if self.routes["hubert"] is None or self._short is not None:
            return True
        raise RuntimeError("GPU streaming must be prepared before capture")

    def short_content(self, audio):
        device = self.routes["hubert"]
        if device is None:
            return self("hubert", {"audio": audio})
        if self._short is None or self._short_device != device:
            raise RuntimeError("Short ContentVec route unavailable")
        return self._short.run(None, {"audio": audio})[0]

    def choose(self, stage, feeds):
        title = self.stages[stage]
        if stage in self.saved:
            device = self.saved[stage]
            self.progress(f"{title} 준비 중  ·  {self.options[device]}")
            try:
                model = self._open(stage, feeds, device)
                result = model.run(None, feeds)[0]
                if np.isfinite(result).all():
                    self.routes[stage], self.sessions[stage] = device, model
                    return result
                del model
            except Exception:
                self.progress(f"{title} 장치를 다시 검사해요.")
        self.progress(f"{title} 검사 중  ·  CPU")
        best = self._open(stage, feeds, None)
        ref, best_ms = measure(best, feeds)
        self.stats[title] = {"CPU": {"median_ms": best_ms}}
        chosen, answer = None, ref
        for device, label in self.options.items():
            if device is None or stage == "astraf0":
                continue
            self.progress(f"{title} 검사 중  ·  {label}")
            candidate = None
            try:
                candidate = self._open(stage, feeds, device)
                output, ms = measure(candidate, feeds)
                delta = relative_error(ref, output)
                passed = delta <= 0.03
                self.stats[title][label] = {"median_ms": ms, "relative_rms_error": round(delta, 7)
                                           if np.isfinite(delta) else None, "valid": passed}
                if passed and (self.force or ms < best_ms * .95):
                    best, answer, best_ms, chosen = candidate, output, ms, device
            except Exception as exc:
                self.stats[title][label] = {"valid": False, "error": type(exc).__name__}
            finally:
                del candidate
        self.routes[stage], self.sessions[stage] = chosen, best
        return answer

    def __call__(self, stage, feeds):
        if stage not in self.sessions:
            return self.choose(stage, feeds)
        try:
            result = self.sessions[stage].run(None, feeds)[0]
            if not np.isfinite(result).all():
                raise FloatingPointError("출력 오류")
            return result
        except Exception:
            if self.routes[stage] is None:
                raise
            self.progress(f"{self.stages[stage]} GPU 오류로 CPU로 전환했어요.")
            self.sessions[stage] = self._open(stage, feeds, None)
            self.routes[stage] = None
            self.remember()
            return self.sessions[stage].run(None, feeds)[0]

    def summary(self):
        return {self.stages[k]: self.options[v] for k, v in self.routes.items()}


def prepare(model, cache, mode="auto", block_ms=240, voice=0, fresh=False, progress=print, *, pitch_method="rmvpe"):
    if model.suffix.lower() == ".toml":
        import beatrice_engine
        progress("Beatrice 2 플러그인 준비 중")
        engine = beatrice_engine.open_model(model, sample_rate=48000, voice=voice)
        return engine, None
    from lite_stream import LiteStream
    from lite_models import prepare_common, prepare_voice
    enc, dec, rate = prepare_voice(model, cache, progress)
    hubert, pitch = prepare_common(cache, progress, pitch_method=pitch_method)
    paths = {"hubert": hubert, pitch_method: pitch, "enc": enc, "dec": dec}
    context = None
    if os.environ.get("VOICE_STUDIO_DECODER") == "fast":
        context = 5 if mode == "eco" else 4
        progress("짧은 합성 구간 검사 중 · 디코더 실험")
    while True:
        route = Router(paths, mode, cache, block_ms, fresh, progress, decoder_context=context)
        options = dict(context_ms=120, fade_ms=20, economy=True) if route.economy else {}
        engine = LiteStream(route, rate=rate, block_ms=block_ms, pitch_method=pitch_method,
                            decoder_context=context, **options)
        try:
            engine.process(probe_audio(engine.block_samples))
            break
        except (InterruptedError, MemoryError):
            raise
        except Exception:
            if context is None or "enc" not in route.sessions:
                raise
            # A third-party split model may have a fixed decoder length.
            # Retry once, before capture and without caching the failed route.
            context = None
            progress("짧은 합성 구간을 지원하지 않아 기존 방식으로 준비해요.")
        del engine, route
    if set(route.sessions) != set(paths):
        raise RuntimeError("모델 검사에 실패했어요.")
    route.remember()
    engine.reset()
    return engine, route


def benchmark(engine, route, block_ms, pitch=0, formant=0, count=30, progress=print, *, process=None):
    """Includes analysis, synthesis, and DSP. Excludes hardware and audio queues."""
    samples = block_ms * 48
    signal = probe_audio(samples * (count+3))
    timings = []
    peak = 0.
    for i, block in enumerate(signal.reshape(-1, samples)):
        if i % 10 == 0:
            progress(f"연속 처리 확인 중  ·  {max(i-3, 0)} / {count}")
        start = time.perf_counter()
        y = process(block) if process is not None else engine.process(block, pitch, formant)
        ms = (time.perf_counter()-start)*1000
        if y.shape != block.shape or not np.isfinite(y).all():
            raise RuntimeError("출력 길이 또는 변환 값이 올바르지 않아요.")
        if i >= 3:
            timings.append(ms)
            peak = max(peak, float(np.max(np.abs(y))))
    if peak < 1e-7:
        raise RuntimeError("검사 신호의 변환 결과가 무음이에요. 게이트나 잡음 제거를 끄고 다시 확인하세요.")
    report = dict(block_ms=block_ms, blocks=count, median_ms=round(statistics.median(timings), 2),
                  p95_ms=round(float(np.percentile(timings, 95)), 2), max_ms=round(max(timings), 2),
                  over_budget=sum(ms>block_ms for ms in timings), logical_processors=os.cpu_count(),
                  engine="RVC" if route else "Beatrice 2", source="synthetic",
                  devices=route.summary() if route else {"VST3": "CPU"},
                  comparison=route.stats if route else {})
    if route is engine and route is not None:
        report.update(profile="resonavi-voice", backend=engine.mode, sdk_abi=1,
                      lookahead_ms=engine.lookahead_ms, fade_ms=engine.crossfade_ms,
                      pitch_method=engine.pitch_method, model_rate_hz=engine.rate,
                      shared_gpu_buffers=bool(engine.shared_active))
    elif route is not None:
        report["ort_intra_op_threads"] = route.threads
        report["profile"] = "eco" if route.economy else "standard"
        report["context_ms"] = 120 if route.economy else 320
        report["fade_ms"] = 20 if route.economy else 30
        report["model_rate_hz"] = engine.rate
        if isinstance(getattr(engine, "decoder_context", None), int):
            report["decoder_context_frames"] = engine.decoder_context
        report["pitch_method"] = engine.pitch_method
        if engine.pitch_method == "astraf0":
            report["pitch_threads"] = 1
    else:
        report["plugin_delay_ms"] = round(engine.latency_samples/48, 2)
    return report
