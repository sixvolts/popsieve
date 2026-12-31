# PopSieve Standalone Hardware Backends

Each backend implements PopSieve's bit-sliced Stage-1 shortlist (and Stage-2 gather-GEMV for GPU backends) against the wave-interleaved word-major index produced by [`include/popsieve.h`](../include/popsieve.h), and includes a **100% bit-exact parity test** against the C99 reference library plus microbenchmarks.

## Available Backends

| Backend | Path | Primitives | Status |
| --- | --- | --- | --- |
| **CPU SIMD (x86-64 AVX2 / ARM64 NEON)** | [`cpu_simd/`](cpu_simd/) | AVX2 `VPSHUFB` 8-lane popcount (`_mm256_maddubs_epi16`); NEON `vcntq_u8` 4-lane popcount | Built & verified (100% parity on Ryzen 7 5800XT AVX2; NEON path ready for ARM64) |
| **AMD ROCm / HIP** | [`hip/`](hip/) | Native `__popc` (`v_bcnt_u32_b32`), LDS bitplanes, parallel rank word filter, Stage-2 `Q8_0`/`F32` gather | Built & verified (100% parity on V620 `gfx1030` Wave32 & MI50 `gfx906` Wave64) |
| **NVIDIA CUDA** | *(planned)* | `__popc`, shared memory, warp shuffle | Direct 1:1 port of `hip/popsieve_hip.hip` |
| **Apple Metal / Vulkan** | *(planned)* | `popcount()` / `bitCount()` | Planned |

## Building & Running

```bash
# CPU SIMD (built automatically by top-level CMake)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/bench_cpu_simd

# AMD ROCm / HIP (requires libpopsieve built above)
make -C backends/hip ARCH=gfx1030
./backends/hip/bench_hip_gfx1030
```
