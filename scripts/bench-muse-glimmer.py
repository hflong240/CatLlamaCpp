"""Run the local Glimmer 1.5 text, OCR and DFlash2 checks on one GPU."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import socket
import statistics
import subprocess
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
CORPUS_HASH = "d9a4965821c9507ebdfb551c288656b2d5fe553234f5183044333ca8a4018267"
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(port, route, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", data, {"Content-Type": "application/json"})
    with CLIENT.open(req, timeout=180 if data else 0.5) as response:
        return json.load(response)


def user(content):
    return [{"role": "user", "content": content}]


def count(port, messages, generate=True):
    body = {"messages": messages, "add_generation_prompt": generate}
    prompt = request(port, "apply-template", body)["prompt"]
    tokens = request(port, "tokenize", {"content": prompt, "add_special": True, "parse_special": True})
    return len(tokens["tokens"])


def cpp_prompt(port):
    source = (ROOT / "src/llama-batch.cpp").read_text(encoding="utf-8")
    question = ("\n\nWrite a standalone C++17 implementation of a batch builder for token IDs, positions and "
                "sequence IDs with a maximum capacity. Return a single code block with the type, implementation "
                "and five tests using assert().")

    def messages(length):
        return user("Use the following C++ code for context.\n\n" + source[:length] + question)

    lo, hi = 0, len(source)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        size = count(port, messages(mid))
        if size == 4096:
            return messages(mid)
        if size < 4096:
            lo = mid
        else:
            hi = mid
    return messages(lo)


def bigcode_prompt(port, path):
    # Magnitude code:4k, lane 0. Size the full conversation, then withhold the last answer.
    import duckdb
    if hashlib.sha256(path.read_bytes()).hexdigest() != CORPUS_HASH:
        raise ValueError("Expected the pinned BigCodeBench v0.1.4 parquet")
    tasks = duckdb.read_parquet(str(path)).project("instruct_prompt, code_prompt, canonical_solution").fetchall()
    system = {"role": "system", "content": "Coding session 0. For each request, write only the self-contained "
              "Python implementation in a single fenced ```python block, with no explanation."}
    turns = []
    for prompt, start, solution in reversed(tasks):
        answer = {"role": "assistant", "content": f"```python\n{start}{solution.rstrip()}\n```"}
        candidate = user(prompt.strip()) + [answer] + turns
        if count(port, [system] + candidate, False) > 4096:
            break
        turns = candidate
    if not turns:
        raise ValueError("BigCodeBench probe does not fit the context")
    return [system] + turns[:-1]


def model_path(folder, pattern):
    paths = list(folder.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one match for {folder / pattern}, found {len(paths)}")
    return str(paths[0])


def run(args, depth):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        str(args.server), "-m", model_path(args.models, "Muse-Glimmer-1.5-30B-*.gguf"),
        "--mmproj", model_path(args.models, "mmproj-Muse-Glimmer-1.5-30B-*.gguf"),
        "--host", "127.0.0.1", "--port", str(port), "--offline", "--no-ui", "--fit", "off",
        "-ngl", "99", "-fa", "on", "-c", "8192", "-b", "1024", "-ub", "512", "-np", "1",
        "--jinja", "--cache-ram", "0", "--reasoning", "off",
        "--chat-template-kwargs", '{"reasoning_effort":"low","current_date":"2026-12-19"}',
    ]
    if depth:
        command += ["-md", model_path(args.models / "dflash", "dflash-Muse-Glimmer-1.5-30B-*.gguf"), "-ngld", "99",
                    "--spec-type", "draft-dflash2", "--spec-draft-n-max", str(depth), "--spec-draft-p-min", str(args.p_min)]
    results = []
    log = args.out / f"server-{depth}.log"
    with log.open("wb") as stream:
        server = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited. See {log}")
                try:
                    if request(port, "health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise TimeoutError(f"Server startup timed out. See {log}")

            def check(name, messages, limit, repetitions=1):
                rates = []
                accepted = drafted = 0
                for _ in range(repetitions):
                    body = dict(messages=messages, temperature=0, top_p=1, seed=42, cache_prompt=False,
                                max_tokens=limit, chat_template_kwargs={"enable_thinking": False})
                    start = time.perf_counter()
                    reply = request(port, "v1/chat/completions", body)
                    wall = time.perf_counter() - start
                    message = reply["choices"][0]["message"]
                    text = message.get("content") or ""
                    t = reply["timings"]
                    if not text.strip() or message.get("reasoning_content") or t["cache_n"]:
                        raise ValueError(f"Unexpected response or cache hit on {name}")
                    if depth and name in ("code:4k", "cpp") and not t.get("draft_n_accepted"):
                        raise ValueError(f"No accepted drafts on {name}. See {log}")
                    results.append(dict(case=name, wall_s=wall, timings=t, answer=text))
                    rates.append(t["predicted_per_second"])
                    accepted += t.get("draft_n_accepted", 0)
                    drafted += t.get("draft_n", 0)
                print(f"{depth:2} {name:10} {t['prompt_n']:4} in {t['predicted_n']:3} out "
                      f"{statistics.median(rates):6.1f} tok/s   {accepted}/{drafted} accepted",
                      flush=True)
                return text

            if check("text", user("What is 19 times 23? Return only the number."), 128).strip() != "437":
                raise ValueError("Wrong arithmetic result")
            check("Chinese", user("\u7528\u4e2d\u6587\u7b80\u77ed\u8bf4\u660e\u4e3a\u4ec0\u4e48\u5730\u7403\u6709\u56db\u5b63\u3002"), 180)
            image = base64.b64encode((ROOT / "tools/mtmd/test-1.jpeg").read_bytes()).decode()
            ocr = check("OCR", user([
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}},
                {"type": "text", "text": "Read this image. Output only the newspaper name, largest headline, and date, exactly as printed."},
            ]), 180)
            if not all(x in ocr.upper() for x in ("NEW YORK TIMES", "MEN WALK ON MOON", "JULY 21", "1969")):
                raise ValueError(f"Wrong newspaper reading {ocr!r}")
            if args.bigcodebench:
                check("code:4k", bigcode_prompt(port, args.bigcodebench), 1024, args.reps)
            check("cpp", cpp_prompt(port), 512, args.reps)
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=30)
    report = args.out / f"result-{depth}.json"
    report.write_text(json.dumps(dict(command=command, runs=results), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--server", type=Path, default=ROOT / "build/bin/Release/llama-server.exe")
    parser.add_argument("--out", type=Path, default=ROOT / "build/muse-bench")
    parser.add_argument("--bigcodebench", type=Path, help="Pinned v0.1.4 parquet. Requires duckdb.")
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 15], help="0 runs without a draft")
    parser.add_argument("--p-min", type=float, default=0)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if args.reps < 1 or not 0 <= args.p_min <= 1 or any(d < 0 or d > 15 for d in args.depths):
        parser.error("Expected reps > 0, p-min in [0, 1] and depths in [0, 15]")
    args.out.mkdir(parents=True, exist_ok=True)
    for depth in args.depths:
        run(args, depth)
