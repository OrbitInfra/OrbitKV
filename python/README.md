# OrbitKV

OrbitKV is a High Performance KV Cache System for LLM Inference.
Its vLLM and SGLang adapters can restore compatible prefixes from DRAM or SSD
after GPU eviction or an engine restart. A Rust Cache Manager owns the cache
and uses OrbiTE as its high-performance transfer engine.

## Installation

Install the published Linux beta in a separate environment for each engine.
With Python 3.11 and a compatible NVIDIA CUDA 13 runtime, choose one command.

```sh
# vLLM 0.33.0
uv pip install --torch-backend=cu130 'orbitkv[vllm]==0.1.0b1'

# SGLang 0.5.23 (in its own environment)
uv pip install --torch-backend=cu130 'orbitkv[sglang]==0.1.0b1'
```

The wheel includes the Python extension and the Manager executable.
Run matching client and Manager builds. The Manager needs compatible PyTorch
and CUDA libraries on the host. The single-node guide shows how to start the
Manager, send a request, restart only the engine and check the restored bytes.
[Single-node quickstart](https://orbitinfra.github.io/OrbitKV/single-node/) ·
[Runtime requirements](https://orbitinfra.github.io/OrbitKV/releases/#packages)

## Engine integration

Start with vLLM V1 (`VLLM_USE_V2_MODEL_RUNNER=0`) or the SGLang
UnifiedRadixCache external linker. Installed GPU serving on the current OrbiTE
path still needs hardware qualification. See the supported layouts, engine
versions and limits before choosing a profile.
[Compatibility](https://orbitinfra.github.io/OrbitKV/compatibility/) ·
[Adapter contracts](https://orbitinfra.github.io/OrbitKV/adapters/)

For native integrations, keep the tensor exporters alive through registration
and hold destination pages until their transfer completes. A caller timeout
does not release accepted native work. The ownership guide covers registration,
restore readiness and drain.
[Ownership guide](https://orbitinfra.github.io/OrbitKV/engine-local-restore/) ·
[Python binding signatures](https://github.com/OrbitInfra/OrbitKV/blob/main/python/orbitkv/orbitkv.pyi)
