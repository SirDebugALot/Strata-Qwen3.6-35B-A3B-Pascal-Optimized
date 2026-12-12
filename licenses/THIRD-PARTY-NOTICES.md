# Third-party notices

This binary package contains components from several projects. Their respective license terms control those components.

- Strata Qwen source and server: see the package-root `LICENSE`.
- The packed-IQ MMQ implementation derives from the pinned llama.cpp/ggml source identified in `SOURCE-PROVENANCE.md`; llama.cpp is licensed under MIT.
- The opt-in Gemma 4 engine adapts selected PolyStrata 0.1.41 sources. PolyStrata is MIT-licensed; see `PolyStrata-LICENSE.txt` and `SOURCE-PROVENANCE.md`.
- NVIDIA CUDA runtime libraries (`cublas64_12.dll` and `cublasLt64_12.dll`): see `NVIDIA-CUDA-LICENSE.txt` in this directory.
- Microsoft Visual C++ runtime libraries: redistributed runtime components used by the Windows executable. Microsoft licensing terms apply.

The Qwen GGUF is not redistributed in this archive. Consult the linked Hugging Face model repository for its license and model card before downloading or redistributing it.
