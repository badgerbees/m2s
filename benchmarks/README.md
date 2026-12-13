# Software baseline reproduction

Run from the repository root while Vivado and other compute workloads are idle. The runner measures the frozen `shared_5m` prompt and cache-boundary sequences used in the KV260 verification. Each sequence has 16 supplied prompt tokens and 80 autoregressive continuation tokens. Batch size is one.

Build the two-bit AVX2 library from an x64 Visual Studio Developer Command Prompt. On Linux, use an AVX2-capable x86-64 machine with a C++ compiler and OpenMP.

```batch
mkdir build\software_baselines
cl /nologo /O2 /arch:AVX2 /openmp /LD /Fo:build\software_baselines\packed_ternary.obj /Fe:build\software_baselines\packed_ternary.dll benchmarks\packed_ternary.cpp
set OMP_WAIT_POLICY=PASSIVE
set TORCHINDUCTOR_COMPILE_THREADS=1
python -m benchmarks.run_software_baselines --native-library build/software_baselines/packed_ternary.dll
```

```bash
mkdir -p build/software_baselines
c++ -O3 -mavx2 -fopenmp -shared -fPIC benchmarks/packed_ternary.cpp -o build/software_baselines/packed_ternary.so
python -m benchmarks.run_software_baselines --native-library build/software_baselines/packed_ternary.so
```

Use a CUDA-enabled PyTorch build with Inductor and a compatible Triton package. The Windows benchmark uses PyTorch 2.10 with CUDA 12.8, `triton-windows` 3.6, and the Visual Studio x64 compiler environment. Use `--device cpu` for a CPU-only replay or `--device cuda` for a CUDA-only replay. A single-device diagnostic can write to another report basename via `--output`.

The runner checks 192 greedy IDs and 393,216 logits before timing each backend. It writes both JSON and Markdown to `reports/baselines/`. Verification, model loading, compilation, and tokenization are outside the measured interval. The CUDA timing includes one synchronization per token.
