# Original omaFace vs. omaFace Rust

## Experimental scanner verification

Project-reported end-to-end timings for `candidate_scanner::verify`
against original omaFace's C++ scanner:

| Camera | CPU clock | Original C++ | Rust candidate | C++ time / Rust time |
| --- | --- | ---: | ---: | ---: |
| RGB | Low clock | 66.95 ms | 36.79 ms | **1.82×** |
| RGB | 4.5 GHz | 31.65 ms | 18.83 ms | **1.68×** |
| IR | Low clock | 49.17 ms | 31.52 ms | **1.56×** |
| IR | 4.5 GHz | 25.86 ms | 16.00 ms | **1.62×** |

These figures describe the experimental verification path. The signed
`0.1.0-6` package used the previous engine; this source snapshot builds
the candidate path. The figures do not measure the time from a live login
prompt to an unlocked session. The raw runs,
sample counts, and exact low-clock setting are not archived here, so
these timings have not been reproduced from this checkout.

## CLI startup

Measured on 2026-11-27 on one Intel Core Ultra 5 322 host (Linux
`7.2.15-4-omarchy`, Bash `5.3.20`). The benchmark used the original Bash
CLI at [`3da6ed3`](https://github.com/L0adn9/omaface/tree/3da6ed3b3fca59d735289890d067d6a9498dead8)
with its PAM support script staged in a temporary prefix, and the native
CLI extracted from the Rust `0.1.0-6` package.

| `omaface --help` | Runs | Median | 95th percentile |
| --- | ---: | ---: | ---: |
| Original omaFace | 300 | 1.852 ms | 2.100 ms |
| omaFace Rust | 300 | 0.322 ms | 0.406 ms |

The original median was **5.75×** the Rust median. Each sample measures
wall-clock time to launch the CLI and wait for successful exit. Both
commands ran alternately on the same pinned logical CPU, with output sent
to `/dev/null`. The first 20 runs per command were discarded. These numbers
do not measure camera capture, model inference, or authentication latency.

## Reproduce

Use an original omaFace checkout and the `omaface` binary from your
[extracted Rust package](../packaging/README.md). No installation or
camera is needed.

```bash
original=/path/to/omaface
rust_cli=/path/to/extracted/usr/bin/omaface
ref=3da6ed3b3fca59d735289890d067d6a9498dead8
scratch=$(mktemp -d)
mkdir -p "$scratch/original/lib/omaface" "$scratch/home"
git -C "$original" show "$ref:bin/omaface" |
    sed "s|@PREFIX@|$scratch/original|g" > "$scratch/original/omaface"
git -C "$original" show "$ref:system/pam.sh" > "$scratch/original/lib/omaface/pam.sh"
chmod +x "$scratch/original/omaface"

python3 - "$scratch/original/omaface" "$rust_cli" "$scratch/home" <<'PY'
import os
import statistics
import subprocess
import sys
import time

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
env = {"PATH": "/usr/bin", "LC_ALL": "C", "HOME": sys.argv[3]}
commands = [(exe, "--help") for exe in sys.argv[1:3]]
results = [[], []]
for run in range(320):
    for i in ((0, 1) if run % 2 == 0 else (1, 0)):
        start = time.perf_counter_ns()
        subprocess.run(commands[i], stdout=subprocess.DEVNULL, check=True, env=env)
        if run >= 20:
            results[i].append((time.perf_counter_ns() - start) / 1_000_000)
for label, times in zip(("Original omaFace", "omaFace Rust"), results):
    print(f"{label}: median={statistics.median(times):.3f} ms, p95={sorted(times)[284]:.3f} ms")
PY
```
