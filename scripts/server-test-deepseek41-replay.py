"""Check greedy replay on a local DeepSeek 4.1 server with one slot and checkpoints enabled."""

import argparse
import json
import urllib.request


CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(port, route, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with CLIENT.open(request, timeout=900) as response:
        return json.load(response)


def generate(port, messages, reuse, limit):
    prompt = post(port, "apply-template", {
        "messages": messages, "chat_template_kwargs": {"thinking_mode": "chat"},
    })["prompt"]
    result = post(port, "completion", {
        "prompt": prompt, "n_predict": limit, "temperature": 0, "top_k": 1, "seed": 12345,
        "cache_prompt": reuse, "return_tokens": True,
    })
    timings = result["timings"]
    cached = timings["cache_n"]
    if bool(cached) != reuse or not result["tokens"] or result["truncated"]:
        raise RuntimeError(f"Unexpected cache or output length: {timings}")
    print(f"prompt={timings['prompt_n']} cached={cached} generated={len(result['tokens'])}", flush=True)
    return result


def compare(label, a, b):
    if a["prompt"] != b["prompt"]:
        raise RuntimeError(f"{label}: rendered prompts differ")
    x, y = a["tokens"], b["tokens"]
    if x != y:
        idx = next((i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x), len(y)))
        raise RuntimeError(f"{label}: first unequal token at index {idx}")
    print(f"{label}: {len(x)} identical token IDs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--long", action="store_true", help="also restore a prefix longer than the SWA window")
    args = parser.parse_args()
    messages = [{"role": "user", "content": (
        "Explain how a language model processes a prompt and generates the next token. "
        "Write three paragraphs for a beginner and include one concrete example."
    )}]
    first = generate(args.port, messages, False, 48)
    second = generate(args.port, messages, False, 48)
    compare("full replay", first, second)
    compare("checkpoint replay", first, generate(args.port, messages, True, 48))

    messages = [{"role": "user", "content": "What is 17 plus 25? Reply with just the number."}]
    answer = generate(args.port, messages, False, 12)
    messages += [
        {"role": "assistant", "content": answer["content"]},
        {"role": "user", "content": "Subtract nine from that answer. Reply with just the number."},
    ]
    followup = generate(args.port, messages, True, 12)
    compare("follow-up", followup, generate(args.port, messages, False, 12))

    if args.long:
        text = "A router selects six experts for each token. Each layer reads its missing weights from disk. "
        messages = [{"role": "user", "content": text * 60 + "Explain how caching reduces these reads."}]
        full = generate(args.port, messages, False, 48)
        replay = generate(args.port, messages, True, 48)
        if replay["timings"]["cache_n"] <= 128:
            raise RuntimeError("Expected a checkpoint beyond the sliding window")
        compare("long checkpoint replay", full, replay)


if __name__ == "__main__":
    main()
