<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg" />
    <img src="docs/_static/logo-light.svg" alt="OrbitKV" width="320" />
  </picture>
</p>

<p align="center"><strong>OrbitKV is a High Performance KV Cache System for LLM Inference.</strong></p>

<p align="center">
  <a href="https://orbitinfra.github.io/OrbitKV/">Documentation</a> |
  <a href="docs/single-node.md">Quickstart</a> |
  <a href="docs/completion-plan.md">Plan</a> |
  <a href="docs/contributing.md">Contributing</a>
</p>

<p align="center">
  <a href="https://github.com/OrbitInfra/OrbitKV/actions/workflows/ci.yml"><img src="https://github.com/OrbitInfra/OrbitKV/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://pypi.org/project/orbitkv/0.1.0/"><img src="https://img.shields.io/badge/PyPI-0.1.0-203b30" alt="OrbitKV 0.1.0 on PyPI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-203b30" alt="Apache 2.0 license" /></a>
</p>

OrbitKV keeps reusable KV for prefixes, documents and conversations beyond GPU memory,
in DRAM, local SSD and peer hosts, for vLLM and SGLang. A Rust Cache Manager owns
identity, placement and leases. [OrbiTE](https://github.com/OrbitInfra/OrbiTE) is the
high-performance transfer engine for local cache copies, storage I/O and peer reads.
On `0.1.0`, OrbitKV integrates the refactored **OrbitRDMA 0.4.0 / OrbiTE 0.1.0** stack
(0-RTT persistent slab RDMA, persistent `LocalOnly` `PinnedMemoryPool` slabs, shared-read
DRAM leases, bounded `io_uring` ring pooling, and warm peer descriptor caching) and Managers
can share an SSD root and
[release a partition’s capacity while its Manager continues serving DRAM](docs/storage-persistence.md#relinquish-a-live-partition).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/architecture-dark.svg" />
  <img src="docs/_static/architecture-light.svg" alt="OrbitKV’s high-performance KV cache system uses OrbiTE, its high-performance transfer engine, to move KV data between GPU memory, DRAM, SSDs and peer hosts." width="960" />
</picture>

## Quick start

On a Linux CUDA 13 host, choose one engine per Python environment. This example
installs the published release with vLLM. For SGLang, select `orbitkv[sglang]==0.1.0`
in a separate environment. See the [prerequisites and restart hit check](docs/single-node.md).

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --torch-backend=cu130 'orbitkv[vllm]==0.1.0'
orbitkv-cache-manager --addr 127.0.0.1:50055 --http-addr 127.0.0.1:9091 --pool-size 8gb
```

In another terminal with that environment activated, choose **vLLM**:

```bash
VLLM_USE_V2_MODEL_RUNNER=0 vllm serve /path/to/immutable-model \
  --enforce-eager --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"OrbitKVConnector","kv_role":"kv_both","kv_connector_module_path":"orbitkv.vllm"}'
```

Or **SGLang**:

```bash
ORBITKV_SGLANG_ENDPOINT=unix:///tmp/orbitkv-50055.sock \
  sglang serve --model-path /path/to/immutable-model --page-size 64 \
  --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled \
  --enable-unified-cache-external-linker --radix-cache-backend orbitkv
```

The published beta targets vLLM 0.33.0 and SGLang 0.5.23. CPU/TCP and io_uring
have CI coverage. Installed GPU serving, RDMA and GDS still require hardware
qualification. See [compatibility](docs/compatibility.md) and [changes since the beta](docs/releases.md).

[Contributing](docs/contributing.md) · [Apache 2.0 license](LICENSE).
