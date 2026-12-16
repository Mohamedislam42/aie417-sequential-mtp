"""Live demo: Base NTP vs Standard MTP vs Improved MTP on one prompt.

For each model it generates a greedy continuation and, for the MTP models, the same continuation with
self-speculative decoding (MTP heads draft, main head verifies), then prints speed and acceptance.
Finally it prints the multi-seed comparison table from `results/final_comparison.md` if it exists.

    python demo.py
    python demo.py --prompt "The history of the Roman Empire" --new-tokens 64
    python demo.py --test-prompt 5          # use the 6th fixed benchmark prompt from the test split
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from main import (
    PHASE2_MODELS,
    CudaGraphTrunk,
    PipelineConfig,
    StandardMTPModel,
    _sync,
    benchmark_prompts,
    checkpoint_path,
    get_device,
    graph_greedy_decode,
    greedy_decode,
    load_trained_model,
    self_speculative_decode,
    set_seed,
)

NAMES = {"base_ntp": "Base NTP", "standard_mtp": "Standard MTP", "improved_mtp": "Improved MTP"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", type=str, default=None, help="Free-text prompt.")
    parser.add_argument("--test-prompt", type=int, default=0, help="Index of a fixed test-split prompt (if --prompt is not given).")
    parser.add_argument("--new-tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42, help="Which trained seed's checkpoints to load.")
    parser.add_argument("--models", nargs="+", default=PHASE2_MODELS, choices=list(NAMES))
    args = parser.parse_args()

    cfg = PipelineConfig(seed=args.seed)
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    tok = AutoTokenizer.from_pretrained(cfg.backbone)

    if args.prompt:
        prompt = tok(args.prompt, return_tensors="pt", add_special_tokens=False).input_ids
    else:
        prompt = benchmark_prompts(cfg)[args.test_prompt : args.test_prompt + 1]
    prompt = prompt.to(device)

    print("=" * 100)
    print("PROMPT:", tok.decode(prompt[0]).strip())
    print("=" * 100)

    rows = []
    for m in args.models:
        ckpt = checkpoint_path(cfg, m)
        if not ckpt.exists():
            print(f"[missing] {ckpt} — train it first: python main.py train --model {m} --seeds {args.seed}")
            continue
        model = load_trained_model(cfg, m, ckpt, device)
        greedy_decode(model, prompt, 4)  # warm-up

        _sync(device)
        t0 = time.perf_counter()
        g_out, _ = greedy_decode(model, prompt, args.new_tokens)
        _sync(device)
        g_sec = time.perf_counter() - t0
        row = {"model": NAMES[m], "greedy_tok_s": args.new_tokens / g_sec, "accepted": None, "speedup": None, "same": None}

        print(f"\n--- {NAMES[m]} (greedy) ---")
        print(tok.decode(g_out[0]).strip())

        if isinstance(model, StandardMTPModel):
            self_speculative_decode(model, prompt, 4)  # warm-up
            _sync(device)
            t0 = time.perf_counter()
            s_out, forwards, acc = self_speculative_decode(model, prompt, args.new_tokens)
            _sync(device)
            s_sec = time.perf_counter() - t0
            row.update(
                spec_tok_s=args.new_tokens / s_sec,
                accepted=sum(acc) / len(acc),
                forwards=forwards,
                speedup=g_sec / s_sec,
                same=bool(torch.equal(g_out, s_out)),
            )
            # show which tokens were produced in multi-token steps
            pieces, pos = [], 0
            for a in acc:
                chunk = tok.decode(s_out[0, pos : pos + a])
                pieces.append(f"[{chunk}]" if a > 1 else chunk)
                pos += a
                if pos >= args.new_tokens:
                    break
            print(f"--- {NAMES[m]} (self-speculative; [brackets] = several tokens accepted in one step) ---")
            print("".join(pieces).strip())
        if device.type == "cuda":  # bonus: static KV cache + CUDA graph (not MTP-specific)
            runner = CudaGraphTrunk(model, step_len=1, max_len=prompt.size(1) + args.new_tokens + 8)
            graph_greedy_decode(runner, prompt, 4)  # warm-up
            _sync(device)
            t0 = time.perf_counter()
            c_out, _ = graph_greedy_decode(runner, prompt, args.new_tokens)
            _sync(device)
            row.update(graph_tok_s=args.new_tokens / (time.perf_counter() - t0),
                       graph_same=bool(torch.equal(g_out, c_out)))
            del runner
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 100)
    print(f"{'Model':<14} {'greedy tok/s':>12} {'spec tok/s':>11} {'tokens/step':>12} {'speedup':>8} {'same text':>10}")
    for r in rows:
        if r["accepted"] is None:
            print(f"{r['model']:<14} {r['greedy_tok_s']:>12.1f} {'—':>11} {'1.00':>12} {'—':>8} {'—':>10}")
        else:
            print(f"{r['model']:<14} {r['greedy_tok_s']:>12.1f} {r['spec_tok_s']:>11.1f} {r['accepted']:>12.2f} {r['speedup']:>7.2f}x {str(r['same']):>10}")
    if any("graph_tok_s" in r for r in rows):
        print("\nBONUS — greedy with static KV cache + CUDA graph (same model, same tokens):")
        print(f"{'Model':<14} {'graph tok/s':>12} {'vs greedy':>10} {'same text':>10}")
        for r in rows:
            if "graph_tok_s" in r:
                print(f"{r['model']:<14} {r['graph_tok_s']:>12.1f} {r['graph_tok_s'] / r['greedy_tok_s']:>9.2f}x {str(r['graph_same']):>10}")

    table = Path(cfg.results_dir) / "final_comparison.md"
    if table.exists():
        text = table.read_text(encoding="utf-8")
        section = text.split("## Required comparison")[1].split("\n## ")[0]
        print("\nMULTI-SEED RESULTS (results/final_comparison.md)" + section)


if __name__ == "__main__":
    main()
