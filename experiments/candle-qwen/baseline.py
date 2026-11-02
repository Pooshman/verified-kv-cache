#!/usr/bin/env python3
"""Build and run the unchanged, pinned Candle Qwen CUDA example."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
REVISION = "59f8e903ca80a32ea7f8514b39748fc979e69e82"
PROMPT = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nIn one sentence, explain what a GPU does.<|im_end|>\n<|im_start|>assistant\n"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


def environment():
    env = dict(os.environ)
    env.update(CARGO_HOME="/tmp/vkv-inference-cargo", CARGO_TARGET_DIR="/tmp/vkv-inference-target",
               CARGO_BUILD_JOBS="4", RAYON_NUM_THREADS="4", CUDA_COMPUTE_CAP="80", CUDA_HOME="/opt/conda")
    env["PATH"] = str(Path.home() / ".cargo/bin") + ":" + env["PATH"]
    env["LIBRARY_PATH"] = "/opt/conda/lib/stubs:/opt/conda/lib:" + env.get("LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = "/opt/conda/lib:" + env.get("LD_LIBRARY_PATH", "")
    return env


def build(root):
    source = Path("/tmp/vkv-inference-candle")
    if not source.exists():
        command(["git", "init", str(source)])
        command(["git", "-C", str(source), "remote", "add", "origin", "https://github.com/huggingface/candle.git"])
    if command(["git", "-C", str(source), "status", "--porcelain"], capture_output=True).stdout:
        raise ValueError("Existing upstream checkout is dirty; use a fresh pod.")
    command(["git", "-C", str(source), "fetch", "--depth=1", "origin", REVISION])
    command(["git", "-C", str(source), "checkout", "--detach", REVISION])
    (source / "Cargo.lock").write_bytes((HERE / "Cargo.lock").read_bytes())
    env = environment()
    command(["cargo", "+1.98.0", "build", "--locked", "--release", "-p", "candle-examples",
             "--example", "qwen", "--features", "cuda"], cwd=source, env=env)
    binary = root / "qwen"
    binary.write_bytes((Path(env["CARGO_TARGET_DIR"]) / "release/examples/qwen").read_bytes())
    binary.chmod(0o755)
    provenance = {"candle_revision": REVISION, "cargo_lock_sha256": sha(HERE / "Cargo.lock"),
                  "binary_sha256": sha(binary), "compute_capability": 80,
                  "rust": command(["rustc", "+1.98.0", "--version"], env=env, capture_output=True).stdout.strip(),
                  "nvcc": command(["nvcc", "--version"], env=env, capture_output=True).stdout.strip()}
    (root / "build.json").write_text(json.dumps(provenance, indent=2) + "\n")


def download(root, pin):
    model = root / ("qwen-" + pin["revision"][:12])
    model.mkdir(parents=True, exist_ok=True)
    for name, expected in pin["files"].items():
        target = model / name
        if target.exists():
            if sha(target) != expected:
                raise ValueError("Existing model file differs from pin: " + name)
            continue
        temporary = None
        try:
            url = f'https://huggingface.co/{pin["repository"]}/resolve/{pin["revision"]}/{name}'
            with urllib.request.urlopen(url, timeout=120) as response, tempfile.NamedTemporaryFile(dir=model, delete=False) as output:
                temporary = Path(output.name)
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if sha(temporary) != expected:
                raise ValueError("Downloaded model file differs from pin: " + name)
            temporary.rename(target)
        finally:
            if temporary and temporary.exists():
                temporary.unlink()
    print("Model files match all pinned SHA-256 values.")
    return model


def run(root, pin, destination):
    model = download(root, pin)
    binary = root / "qwen"
    build_info = json.loads((root / "build.json").read_text())
    if build_info["binary_sha256"] != sha(binary) or build_info["cargo_lock_sha256"] != sha(HERE / "Cargo.lock"):
        raise ValueError("Build does not match retained binary/lock; rebuild first.")
    destination.mkdir(parents=True, exist_ok=False)
    args = [str(binary), "--model", "2-0.5b", "--weight-path", ".", "--seed", "299792458",
            "--repeat-penalty", "1", "--sample-len", "128", "--prompt", PROMPT]
    results = []
    for index in (1, 2):
        with (destination / f"run-{index}.txt").open("w") as output, (destination / f"run-{index}.stderr.txt").open("w") as errors:
            command(args, cwd=model, env=environment(), stdout=output, stderr=errors, timeout=600)
        results.append((destination / f"run-{index}.txt").read_text())
    decoded = []
    counts = []
    for output in results:
        header, text = output.split("loaded the model in ", 1)
        del header
        text = text.split("\n", 1)[1]
        match = re.search(r"\n(\d+) tokens generated \([^\n]+\)\n$", text)
        if not match or int(match[1]) == 0:
            raise ValueError("Missing successful generation summary; inspect retained output.")
        decoded.append(text[:match.start()])
        counts.append(int(match[1]))
    record = {"build": build_info, "model": pin, "command": args, "cwd": str(model),
              "dtype": "BF16 (upstream CUDA default)", "decoding": "greedy (temperature omitted)",
              "gpu": command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True).stdout,
              "project_commit": command(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], capture_output=True).stdout.strip(),
              "printed_prompt_and_completion_equal": decoded[0] == decoded[1], "generated_tokens": counts,
              "limits": "Unmodified engine smoke test; no adapter, proof, page growth or performance claim."}
    (destination / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    if not record["printed_prompt_and_completion_equal"]:
        raise ValueError("Repeated decoded output differs; inspect retained output.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "download", "run"))
    parser.add_argument("--output", type=Path, help="New output directory for two inference runs")
    args = parser.parse_args()
    root = PROJECT / ".tools/inference"
    root.mkdir(parents=True, exist_ok=True)
    pin = json.loads((HERE / "model.json").read_text())
    if args.action == "build":
        build(root)
    elif args.action == "download":
        download(root, pin)
    elif args.output:
        run(root, pin, args.output.resolve())
    else:
        parser.error("run requires --output NEW_DIRECTORY")


if __name__ == "__main__":
    main()
