"""Mock native startup failures without loading a VST3 or opening audio."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bootstrap
from beatrice_engine import _vst


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(TemporaryDirectory()))
        base = root / "python.exe"
        base.touch()
        (root / "pyvenv.cfg").write_text(f"home = {root}\n", encoding="utf-8")
        req = root / "requirements.txt"
        req.write_text("fixture", encoding="utf-8")
        self.ready = root / ".lite-ready"
        self.stack.enter_context(patch.multiple(bootstrap, BASE=base, ENV=root, PYTHON=base,
                                                REQ=req, READY=self.ready))
        self.run = self.stack.enter_context(patch.object(bootstrap.subprocess, "run"))
        self.launch = self.stack.enter_context(patch.object(bootstrap.subprocess, "call", return_value=0))
        self.err = self.stack.enter_context(redirect_stderr(StringIO()))
        self.out = self.stack.enter_context(redirect_stdout(StringIO()))

    def start(self, *args):
        with patch.object(bootstrap.sys, "argv", ["bootstrap.py", *args]):
            return bootstrap.main()

    def test_missing_ort_dll_allows_plain_beatrice_and_check_reports_failure(self):
        failed = subprocess.CompletedProcess([], 1, stdout="", stderr="ImportError: DLL load failed\n")
        self.run.side_effect = [None, None, failed, None, failed]
        self.assertEqual(self.start(), 0)
        self.launch.assert_called_once()
        self.assertTrue(self.ready.exists())
        self.assertIn("vc_redist.x64.exe", self.err.getvalue())
        self.assertIn("Beatrice", self.err.getvalue())
        self.assertIn("DLL load failed", self.err.getvalue())
        self.assertEqual(self.start("--check"), 1)
        self.launch.assert_called_once()
        self.assertNotIn(" OK", self.out.getvalue())
        calls = [c.args[0] for c in self.run.call_args_list]
        self.assertEqual(sum("pip" in cmd for cmd in calls), 1)
        self.assertEqual([cmd[-1] for cmd in calls[1:]], [bootstrap.CORE_PROBE, bootstrap.ORT_PROBE] * 2)

    def test_native_ort_crash_skips_success_message(self):
        self.run.side_effect = [None, None, subprocess.CompletedProcess([], 3221225501, "", "")]
        self.assertEqual(self.start("--check"), 1)
        self.assertIn("3221225501", self.err.getvalue())
        self.assertNotIn(" OK", self.out.getvalue())
        self.launch.assert_not_called()

    def test_core_failure_still_blocks_launch(self):
        self.run.side_effect = [None, subprocess.CalledProcessError(1, "core probe")]
        self.assertEqual(self.start(), 1)
        self.assertFalse(self.ready.exists())
        self.launch.assert_not_called()

    def test_cpu_provider_is_enough_and_warm_launch_skips_probes(self):
        self.run.side_effect = [None, None, subprocess.CompletedProcess([], 0, "CPUExecutionProvider", "")]
        self.assertEqual(self.start("--check"), 0)
        self.assertIn("Voice Studio Lite OK", self.out.getvalue())
        self.launch.assert_not_called()
        self.assertEqual(self.start(), 0)
        self.assertEqual(self.run.call_count, 3)
        self.launch.assert_called_once()


class BeatriceCompatibilityTests(unittest.TestCase):
    def test_unsupported_os_is_distinguished_from_missing_avx2(self):
        kernel = Mock()
        kernel.IsProcessorFeaturePresent.return_value = 0
        for build, phrase in ((18363, "19041"), (19041, "AVX2 지원 CPU"), (22631, "AVX2 지원 CPU")):
            with self.subTest(build=build), ExitStack() as stack:
                load = stack.enter_context(patch.object(_vst.c, "WinDLL", create=True))
                stack.enter_context(patch.object(_vst.c, "windll", SimpleNamespace(kernel32=kernel), create=True))
                stack.enter_context(patch.object(_vst.sys, "getwindowsversion", create=True,
                                                 return_value=SimpleNamespace(build=build)))
                with self.assertRaisesRegex(RuntimeError, phrase):
                    _vst._load_plugin(Path("not-loaded.vst3"), stack)
                kernel.IsProcessorFeaturePresent.assert_called_with(40)
                load.assert_not_called()
