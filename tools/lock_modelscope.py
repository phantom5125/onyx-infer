import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ("transformer/", "vae/", "tokenizer/", "processor/", "text_encoder/")
EXACT = {"model_index.json", "pdd_config.json", "pdd_fused_heads.safetensors"}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("h3-image", "h3-fl2va"), default="h3-image")
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.model == "h3-fl2va":
        args.repo = args.repo or "MiniMax/MiniMax-H3"
        args.revision = args.revision or "824573e7e59eb2f7c69efe82081c5092a19400b0"
        args.output = args.output or ROOT / "config/sources/h3-fl2va-files.json"
    else:
        args.repo = args.repo or "MiniMax/MiniMax-H3-Image"
        args.revision = args.revision or "df334556f585a596a710cf4f7ce3a567c0738ee5"
        args.output = args.output or ROOT / "config/sources/h3-image-files.json"
    query = urlencode({"Revision": args.revision, "Recursive": "true"})
    url = f"https://modelscope.cn/api/v1/models/{quote(args.repo)}/repo/files?{query}"
    with urlopen(url, timeout=60) as response:
        payload = json.load(response)
    if payload.get("Code") != 200:
        raise RuntimeError(payload)
    if args.model == "h3-fl2va":
        selected = lambda path: path in {"LICENSE", "model_index.json"} or path.startswith("FL2VA/")
        expected = None
    else:
        selected = lambda path: path in EXACT or path.startswith(PREFIXES)
        expected = 53
    files = [
        {"path": item["Path"], "bytes": item["Size"], "sha256": item["Sha256"]}
        for item in payload["Data"]["Files"]
        if item["Type"] == "blob" and selected(item["Path"])
    ]
    files.sort(key=lambda item: item["path"])
    if expected is not None and len(files) != expected:
        raise RuntimeError(f"Expected {expected} selected files, found {len(files)}")
    if args.model == "h3-fl2va" and not any(item["path"] == "FL2VA/transformer/config.json" for item in files):
        raise RuntimeError("FL2VA transformer config is missing")
    for item in files:
        if len(item["sha256"]) != 64:
            raise RuntimeError(f"Missing SHA-256: {item['path']}")
    lock = {
        "transport": "modelscope",
        "repo_id": args.repo,
        "revision": args.revision,
        "files": files,
        "total_bytes": sum(item["bytes"] for item in files),
        "tree_sha256": hashlib.sha256(canonical_json(files)).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n")
    print(f"Locked {len(files)} files, {lock['total_bytes']} bytes, tree {lock['tree_sha256']}")


if __name__ == "__main__":
    main()
