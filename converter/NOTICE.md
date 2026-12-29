# Lite RVC converter

The encoder, decoder and dynamic attention export in `export.py` are adapted
from [Voice Studio Mobile](https://github.com/ys05086/rvc-voice-studio-mobile)
(`converter/rvc2phone.py`). The vendored `rvc/` model code comes from
[Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI).
The MIT license and copyright notices are in [rvc/LICENSE](rvc/LICENSE).

The converter runs locally. When a new RVC v2 F0 checkpoint is opened, Lite
uses a separate CPU Python environment with the packages in `requirements.txt`.
These are installed on demand under their respective licenses. Prepared
`.enc.onnx` and `.dec.onnx` pairs skip this step. Lite uses speaker 0.
Only open trusted checkpoints and ONNX files that you have permission to use.

The shared [common-v1 releases](https://github.com/ys05086/rvc-voice-studio-mobile/releases/tag/common-v1)
are downloaded separately and checked against their published sizes and SHA-256
digests. The [mobile notice](https://github.com/ys05086/rvc-voice-studio-mobile/blob/main/NOTICE.md)
identifies the original sources and terms.

* `hubert.onnx` uses [ContentVec](https://huggingface.co/lengyue233/content-vec-best)
  (Qian et al., ICML 2022) on HuBERT base, with MIT terms for ContentVec and fairseq.
* `rmvpe.onnx` uses [RMVPE weights](https://huggingface.co/lj1995/VoiceConversionWebUI)
  (Wei et al., Interspeech 2023), listed as MIT there. The original
  [RMVPE source](https://github.com/Dream-High/RMVPE) is Apache-2.0.

Voice models, shared weights and converter packages are excluded from the source.
An offline installation can point `VOICE_LITE_COMMON` at an existing directory
containing the two common-v1 ONNX files and `VOICE_LITE_CONVERTER_PYTHON` at
an interpreter with the converter requirements already installed.
