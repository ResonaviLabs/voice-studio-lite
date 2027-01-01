"""One short-lived process per check or stream keeps native sessions out of the UI."""
import json
import os
import platform
import time
from pathlib import Path

from live_controls import Controls


def hardware():
    """Only product identifiers. Never include host, account, or audio device names."""
    data = {"os": platform.version()}
    if os.name == "nt":
        import winreg
        import ctypes as c
        class ProcessMemory(c.Structure):
            _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32),
                        ("peak", c.c_size_t), ("current", c.c_size_t), ("rest", c.c_size_t * 7)]

        memory = ProcessMemory()
        memory.cb = c.sizeof(memory)
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(memory), memory.cb):
            data["worker_working_set_mib"] = round(memory.current / 1048576, 1)
            data["worker_peak_working_set_mib"] = round(memory.peak / 1048576, 1)
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                data["processor"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return data


def prepare_chain(request, progress):
    """Open exactly one inference engine in the worker. The chain owns it."""
    from lite_effects import VoiceChain
    model = Path(request["model"])
    mode, block = request["mode"], request["block"]
    beatrice = model.suffix.lower() == ".toml"
    sdk = not beatrice and str(mode).startswith("sdk:")
    denoise = request.get("denoise", False)
    pitch_method = request.get("pitch_method", "rmvpe")
    if not sdk and (not beatrice or denoise):
        try:
            import onnxruntime  # noqa: F401
        except (ImportError, OSError) as exc:
            from bootstrap import ort_failure_message
            raise RuntimeError(ort_failure_message(exc)) from exc

    if sdk:
        from lite_sdk import SdkStream
        engine = route = SdkStream(model, mode, block, pitch_method=pitch_method,
                                   formant=request.get("formant", 0), progress=progress,
                                   sdk_root=request.get("sdk_root"))
    else:
        from lite_engine import prepare
        engine, route = prepare(model, Path(request["cache"]), mode, block,
                                request["voice"], request["check"], progress,
                                pitch_method=pitch_method)
    try:
        if route and not sdk and not request["check"]:
            engine.prepare_content_gpu(bool(request.get("content_gpu")))
        if denoise:
            progress("FastEnhancer Tiny 준비 중")
        return engine, route, VoiceChain(engine, rvc=route is not None, denoise=denoise)
    except BaseException:
        if sdk or beatrice:
            engine.close()
        raise


def run(request, stop, params, events):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    engine = route = chain = None

    def progress(text):
        if stop.is_set():
            raise InterruptedError("중단")
        events.put(("info", str(text).splitlines()[-1][:160]))

    try:
        from lite_engine import benchmark
        ms, check = request["block"], request["check"]
        engine, route, chain = prepare_chain(request, progress)
        if stop.is_set():
            return
        if check:
            controls = Controls(*params[:])
            result = benchmark(engine, route, ms, count=40, progress=progress,
                               process=lambda x: chain.process(x, controls))
            result["effects"] = chain.report(controls)
            result.update(hardware())
            if route and route is not engine:
                import onnxruntime as ort
                result["onnxruntime"] = ort.__version__
            events.put(("result", result))
            return

        from audio_io import AudioLoop, devices
        if route is engine:
            used = "Resonavi Voice  ·  " + "  ·  ".join(route.summary().values())
        elif route and route.economy:
            engine.skip_silence = True
            tracker = "AstraF0" if engine.pitch_method == "astraf0" else "RMVPE"
            used = f"CPU 절약  ·  {route.threads}스레드  ·  {tracker}  ·  문맥 120 ms"
        elif route:
            used = "  ·  ".join(f"{title} {name.split(' · ')[0]}" for title, name in route.summary().items())
        else:
            used = f"Beatrice 2  ·  CPU  ·  플러그인 지연 {engine.latency_samples/48:.1f} ms"
        if route and isinstance(getattr(engine, "decoder_context", None), int):
            used += "  ·  디코더 실험"
        if chain.noise:
            used += f"  ·  잡음 제거 +{chain.delay_ms:.1f} ms"
        inputs, outputs = devices()
        if request["input"] not in inputs or request["output"] not in outputs:
            raise ValueError("장치 구성이 바뀌었어요. 앱을 다시 열고 장치를 선택해 주세요.")
        monitor = request.get("monitor")
        monitor_id = outputs.get(monitor)
        announced = False
        last, warning = 0., ""
        capture_drops = 0
        selection = "original"
        content_state = None

        def select_content(profile):
            nonlocal selection
            if profile == selection:
                return
            selection = profile
            try:
                engine.set_content_profile(selection)
            except ValueError:
                # The saved profile may be unavailable on this route.
                # Report the actual fallback without erasing the preference.
                events.put(("warning", "현재 사용할 수 없는 발음 추출 방식이에요."))

        def report_content():
            nonlocal content_state
            # Acknowledge the selection even if the engine rejected it or
            # fell back. Avoid queueing identical snapshots on every block.
            state = dict(engine.content_status(), selection=selection)
            if state != content_state:
                events.put(("contentvec", state))
                content_state = state

        def convert(block):
            nonlocal last, warning, capture_drops, announced
            if not announced:
                output = ("Resonavi Audio" if loop.output_backend == "resonavi"
                          else f"기존 출력 ({loop.output_reason})")
                events.put(("route", f"{output}  ·  {used}"))
                if monitor and monitor_id is None:
                    events.put(("warning", "모니터 장치를 찾지 못해 기본 출력만 사용해요."))
                announced = True
            if route and loop.capture_drops != capture_drops:
                capture_drops = loop.capture_drops
                engine.reset()
            controls = Controls(*params[:])
            if route:
                select_content(controls.content_profile)
            loop.monitor_gain = 10**(controls.monitor_db/20.)
            if loop.monitor_error and loop.monitor_error != warning:
                warning = loop.monitor_error
                events.put(("warning", warning))
            if time.perf_counter() - last >= .15:
                events.put(("stats", (loop.process_ms, loop.underruns, loop.drops, loop.peak,
                                      loop.buffer_ms, loop.monitor_underruns, loop.over_budget, loop.last_idle_block)))
                last = time.perf_counter()
            result = chain.process(block, controls)
            if route:
                report_content()
            loop.idle_block = bool(route and engine.skipped_last)
            return result

        if route:
            # Restore before the first acknowledgement and before capture.
            select_content(Controls(*params[:]).content_profile)
        loop = AudioLoop(inputs[request["input"]], outputs[request["output"]], ms*48, convert,
                         monitor_id=monitor_id, monitor_gain=10**(Controls(*params[:]).monitor_db/20.))
        if route:
            report_content()
        loop.run(stop)
    except InterruptedError:
        pass
    except Exception as exc:
        if not stop.is_set():
            events.put(("error", str(exc)[-1300:] or type(exc).__name__))
    finally:
        if chain is not None:
            chain.close()


def save_result(folder, result):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / time.strftime("Lite-%Y%m%d-%H%M%S.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
