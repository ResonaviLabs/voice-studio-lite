"""Headless tests for the same DSP path used by live audio and diagnostics."""
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np
from lite_effects import MicGate, VoiceChain
from live_controls import Controls
from lite_engine import benchmark


def passthrough():
    engine = Mock(latency_samples=1832)
    engine.process.side_effect = lambda x, pitch, formant: x
    return engine


class EffectsTests(TestCase):
    def test_defaults_are_identity_and_never_open_noise_model(self):
        x = np.linspace(-.5,.5,960,dtype=np.float32)
        with patch("lite_noise.NoiseReducer", side_effect=AssertionError("should not initialize")):
            chain = VoiceChain(passthrough(),rvc=False)
            self.assertIs(chain.process(x, Controls()), x)
            self.assertIs(chain.process(x, Controls(expand=1.5, keep=0)), x)
            chain.engine.configure_pitch.assert_not_called()
            self.assertEqual(chain.delay_ms,0)
            chain.close()

    def test_live_pitch_and_gain(self):
        x = np.full(960,.2,np.float32)
        chain = VoiceChain(passthrough(),rvc=True)
        controls = Controls(input_db=6,output_db=-3,pitch=5,formant=-1.5)
        np.testing.assert_allclose(chain.process(x,controls),x*10**(3/20),rtol=1e-6)
        self.assertEqual(chain.engine.process.call_args.args[1:],(5,-1.5))
        chain.process(x,controls._replace(output_db=0))
        chain.engine.configure_pitch.assert_called_once_with(**controls.pitch_settings())
        controls = controls._replace(expand=1.3, high_ratio=2, low_ratio=2, keep=0)
        chain.process(x,controls)
        chain.engine.configure_pitch.assert_called_with(**controls.pitch_settings())
        self.assertEqual(chain.engine.configure_pitch.call_count,2)
        np.testing.assert_allclose(x,.2)

    def test_gate_attack_hold_release_and_partition(self):
        x = np.repeat(np.array([.001,.5,.001],np.float32),[2400,960,9600])
        gate = MicGate()
        y = gate.apply(x,-40)
        self.assertTrue(np.all(y[:2400]==0))
        self.assertLess(y[2400],.01)
        np.testing.assert_allclose(y[2640:3360],.5)
        np.testing.assert_allclose(y[3360:5760],.001)
        self.assertLess(y[7200],.0006)
        self.assertTrue(np.all(y[-960:]==0))
        gate = MicGate()
        split = np.concatenate([gate.apply(chunk,-40) for chunk in np.split(x,27)])
        np.testing.assert_array_equal(split,y)
        self.assertIs(gate.apply(x,-90),x)

    def test_benchmark_uses_actual_processing_and_reports_latency(self):
        engine = passthrough()
        chain = VoiceChain(engine, rvc=False, denoise=True)
        self.addCleanup(chain.close)
        c = Controls(strength=75, gate_db=-60)
        result = benchmark(engine,None,20,count=12,progress=lambda _:None,process=lambda x:chain.process(x,c))
        self.assertEqual(chain.blocks,15)
        self.assertEqual(result["plugin_delay_ms"],38.17)
        self.assertEqual(chain.report(c)["noise_delay_ms"],21.33)
        self.assertGreater(chain.report(c)["noise_mean_ms"],0)
        self.assertIsNone(chain.report(c)["pitch_settings"])
