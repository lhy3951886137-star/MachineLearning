"""Fetch offline Linux wheels; verify every file against official PyPI SHA256."""
from pathlib import Path
import concurrent.futures as cf
import hashlib
import json
import math
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "vendor/wheels"
PACKAGES = dict([
    ("mani-skill", "3.0.1"), ("sapien", "3.0.3"), ("gymnasium", "0.29.1"),
    ("numpy", "1.26.4"), ("mplib", "0.1.1"), ("pytorch-kinematics", "0.7.6"),
    ("arm-pytorch-utilities", "0.5.0"), ("pytorch-seed", "0.2.0"),
    ("dacite", "1.9.2"), ("transforms3d", "0.4.2"), ("trimesh", "4.10.0"),
    ("tyro", "0.8.14"), ("docstring-parser", "0.17.0"), ("typeguard", "4.4.4"),
    ("shtab", "1.7.2"), ("rich", "14.2.0"), ("GitPython", "3.1.45"),
    ("gitdb", "4.0.12"), ("smmap", "5.0.2"), ("farama-notifications", "0.0.4"),
    ("cloudpickle", "3.1.2"), ("safetensors", "0.5.3"),
    ("lxml", "5.4.0"), ("PyYAML", "6.0.2"), ("defusedxml", "0.7.1"),
    ("huggingface-hub", "0.33.2"), ("hf-xet", "1.1.10"),
    ("nvidia-ml-py", "12.570.86"), ("tabulate", "0.9.0"),
    ("importlib-resources", "6.5.2"), ("pyperclip", "1.11.0"),
    ("requests", "2.32.3"), ("urllib3", "2.5.0"), ("certifi", "2025.8.3"),
    ("idna", "3.10"), ("charset-normalizer", "3.4.3"),
    ("markdown-it-py", "3.0.0"), ("mdurl", "0.1.2"),
])


def fetch(url, headers=None):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=35) as q:
                return q.read(), q.status
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1)


def metadata(item):
    name, version = item
    raw, _ = fetch(f"https://pypi.org/pypi/{name}/{version}/json")
    d = json.loads(raw)
    candidates = []
    for f in d["urls"]:
        n = f["filename"]
        if not n.endswith(".whl"):
            continue
        if "none-any" in n or ("x86_64" in n and "manylinux" in n and ("cp311-cp311" in n or "abi3" in n)):
            candidates.append(f)
    assert candidates, (name, version)
    f = sorted(candidates, key=lambda x: ("cp311-cp311" not in x["filename"], x["filename"]))[0]
    f["package"], f["version"] = name, version
    f["mirror_url"] = f["url"].replace("https://files.pythonhosted.org/packages/", "https://pypi.tuna.tsinghua.edu.cn/packages/")
    return f


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(metadata, PACKAGES.items()))
    chunk_size = 4 * 1024 * 1024
    jobs = []
    for f in files:
        p = DEST / f["filename"]
        if p.exists() and sha(p) == f["digests"]["sha256"]:
            continue
        for i in range(math.ceil(f["size"] / chunk_size)):
            jobs.append((f, i))
    parts = DEST / ".parts"
    parts.mkdir(exist_ok=True)

    def chunk(job):
        f, i = job
        start = i * chunk_size
        end = min(start + chunk_size, f["size"]) - 1
        p = parts / (f["filename"] + f".{i:04}.part")
        if p.exists() and p.stat().st_size == end - start + 1:
            return
        b, status = fetch(f["mirror_url"], {"Range": f"bytes={start}-{end}"})
        assert len(b) == end - start + 1 and (status == 206 or f["size"] <= chunk_size), (f["filename"], i, len(b), status)
        p.write_bytes(b)

    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        for i, _ in enumerate(pool.map(chunk, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(json.dumps({"downloaded_chunks": i, "total_chunks": len(jobs)}), flush=True)
    for f in files:
        p = DEST / f["filename"]
        if not (p.exists() and sha(p) == f["digests"]["sha256"]):
            with p.open("wb") as out:
                for i in range(math.ceil(f["size"] / chunk_size)):
                    out.write((parts / (f["filename"] + f".{i:04}.part")).read_bytes())
        assert p.stat().st_size == f["size"] and sha(p) == f["digests"]["sha256"], f["filename"]
    (ROOT / "vendor/wheel_manifest.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "verified_wheels": len(files), "bytes": sum(f["size"] for f in files)}), flush=True)


if __name__ == "__main__":
    main()
