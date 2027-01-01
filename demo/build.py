"""Build one offline HTML file from the frozen models. No runtime server."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

demo = Path(__file__).resolve().parent
root = demo.parent
lock = json.loads((root / "freeze.json").read_text())["sha256"]
page = (demo / "template.html").read_text()
for name in ("shrink_160_int", "cnn"):
    filename = f"models/{name}.dat"
    data = (root / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != lock[filename]:
        raise SystemExit(f"{filename} differs from the Experiment 3 freeze")
    page = page.replace(f"@{name}_size@", str(len(data)))

local = root / "runs/wasi-sysroot"
sysroot = os.getenv("WASI_SYSROOT", local if local.exists() else "/usr/share/wasi-sysroot")
with tempfile.TemporaryDirectory() as tmp:
    wasm = Path(tmp) / "inference.wasm"
    subprocess.run([
        "clang++", "--target=wasm32-wasip1", f"--sysroot={sysroot}", "-std=c++17", "-Wno-c23-extensions",
        "-O3", "-ffast-math", "-fno-strict-aliasing", "-msimd128", "-mbulk-memory",
        "-nostdlib", "-Wl,--no-entry,--strip-all,--export-memory",
        "-Wl,--export=image,--export=shrink_160_int,--export=cnn",
        demo / "inference.cpp", "-o", wasm,
    ], check=True)
    page = page.replace("@wasm@", base64.b64encode(wasm.read_bytes()).decode("ascii"))

output = demo / "index.html"
output.write_text(page)
print(f"{output} ({output.stat().st_size:,} bytes)")
