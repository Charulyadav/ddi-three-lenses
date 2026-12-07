#!/usr/bin/env python3
"""LoRA fine-tuning of an open instruction LLM for DDI pair classification (owner: Tejas).

The model learns to answer every pair with the same JSON as the prompting runs,
{"label": "<label>"}, and each answer is checked with the same Pydantic parser.
Only small LoRA adapter weights are trained; the base model stays frozen.

Run from the repository root, on a GPU (Google Colab works):

  # 1. smoke test: a few hundred pairs, one epoch, a few minutes
  python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id smoke-ft \\
      --epochs 1 --max-train 300 --val-limit 100 --test-limit 100

  # 2. baselines on the same model, no training (batched, so fast)
  python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id zeroshot-qwen1.5b --epochs 0
  python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id fewshot-qwen1.5b --epochs 0 --few-shot 1

  # 3. tuning runs: train + validation only, the test set is not touched
  python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id tune-lr2e-4 --lr 2e-4 --no-test

  # 4. the final fine-tuned run, scored on the test set
  python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id ft-qwen1.5b_seed1 --seed 1

Training uses the training file minus the shared validation documents
(data/splits/val_docs.txt). Every interaction pair is used each epoch, plus
--neg-ratio negatives per interaction, freshly drawn each epoch. The epoch with
the best validation micro F1 is kept.

Outputs
  preds/llm_<run_id>.csv                     full test runs, team format (method = llm)
  results/llm_dryrun/llm_<run_id>.csv        smoke runs (--max-train or --test-limit)
  results/llm_logs/<run_id>.jsonl            one line per test pair: raw answer, valid, error
  results/llm_logs/<run_id>.config.json      settings
  results/llm_logs/<run_id>.train.json       validation history, times, parameter counts, GPU
  outputs/llm_lora/<run_id>/                 the best LoRA adapter (git-ignored, too big for GitHub)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import REPO, find_instance_file, load_pairs  # noqa: E402
from ft_core import (IGNORE_INDEX, answer_text, chat_text, encode_example, epoch_sample,  # noqa: E402
                     messages_for, pad_right, read_id_file, restrict, split_train_val)
from parsing import parse_answer  # noqa: E402
from prompting import PROMPT_VERSION, select_few_shot  # noqa: E402

RUN_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
COLUMNS = ["instance_id", "gold", "pred", "method", "run_id"]


def parse_args(argv=None):
    """Parse the command-line options for fine-tuning and evaluation."""
    ap = argparse.ArgumentParser(description="LoRA fine-tuning (and batched zero/few-shot evaluation) for DDI pairs.")
    ap.add_argument("--model", required=True, help="Hugging Face model ID, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--run-id", required=True, help="short lowercase name, e.g. ft-qwen1.5b_seed1")
    ap.add_argument("--epochs", type=int, default=2, help="training epochs; 0 = evaluate the base model only")
    ap.add_argument("--few-shot", type=int, default=0, metavar="K",
                    help="with --epochs 0: K training examples per label in the prompt")
    ap.add_argument("--prompt", choices=["full", "short"], default="full",
                    help="full = the zero-shot prompt with label definitions; short = compact instruction (faster)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch-size x grad-accum")
    ap.add_argument("--max-len", type=int, default=1024, help="longer training examples are skipped, not cut")
    ap.add_argument("--neg-ratio", type=float, default=2.0, help="negatives per interaction each epoch; 0 = all")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps for learning-rate warm-up")
    ap.add_argument("--patience", type=int, default=1, help="epochs without validation improvement before stopping")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA: load the base model in 4 bit (CUDA + bitsandbytes)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing: less memory, slower")
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--train-file", help="default: the train file in data/processed/")
    ap.add_argument("--test-file", help="default: the test file in data/processed/")
    ap.add_argument("--val-file", default=str(REPO / "data" / "splits" / "val_docs.txt"),
                    help="shared validation document IDs")
    ap.add_argument("--train-ids", help="learning curve: instance-ID file, e.g. data/splits/lc_25_seed1.txt")
    ap.add_argument("--max-train", type=int, help="smoke test: cap training examples per epoch")
    ap.add_argument("--val-limit", type=int, help="validate on this many random validation pairs (faster epochs)")
    ap.add_argument("--test-limit", type=int, help="smoke test: predict only this many test pairs")
    ap.add_argument("--no-test", action="store_true", help="tuning run: stop after validation, don't touch the test set")
    ap.add_argument("--out-dir", default=str(REPO / "outputs" / "llm_lora"), help="where LoRA adapters are saved")
    ap.add_argument("--checkpoint-dir", default=str(REPO / "results" / "llm_logs"),
                    help="evaluation-only runs (--epochs 0) save test answers here as they go; running the same "
                         "command again continues where it stopped (put it on Google Drive to survive a Colab reset)")
    return ap.parse_args(argv)


def load_team_eval():
    """The shared eval script, loaded by path (a pip package called 'evaluate' may also exist)."""
    path = REPO / "eval" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("team_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rel(p: Path) -> str:
    """Return p relative to the repository root, or unchanged if it is outside the repo."""
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def main(argv=None) -> int:
    """Run one fine-tuning or evaluation-only run end to end: load data and model, train, predict, save.

    Returns the exit code.
    """
    args = parse_args(argv)
    if not RUN_ID.match(args.run_id):
        print("Error: --run-id must be lowercase letters, digits, '.', '_' or '-'", file=sys.stderr)
        return 1
    if args.few_shot and args.epochs:
        print("Error: --few-shot is for evaluation-only runs (--epochs 0). The fine-tuned model is "
              "evaluated without examples.", file=sys.stderr)
        return 1

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    team_eval = load_team_eval()
    rng = random.Random(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---------------- data ----------------
    train_file = Path(args.train_file) if args.train_file else find_instance_file("train")
    test_file = Path(args.test_file) if args.test_file else find_instance_file("test")
    train_all, _ = load_pairs(train_file, "train")
    test, _ = load_pairs(test_file, "test")
    train, val = split_train_val(train_all, read_id_file(args.val_file))
    if args.train_ids:
        train = restrict(train, read_id_file(args.train_ids))
    if args.val_limit and len(val) > args.val_limit:
        val = sorted(rng.sample(val, args.val_limit), key=lambda p: p["instance_id"])
    if args.test_limit and len(test) > args.test_limit:
        test = sorted(rng.sample(test, args.test_limit), key=lambda p: p["instance_id"])
    smoke = bool(args.max_train or args.test_limit)   # only these change the test predictions
    n_pos = sum(p["label"] != "negative" for p in train)
    print(f"Data: train {len(train)} pairs ({n_pos} interactions), validation {len(val)}, test {len(test)}")

    examples = []
    if args.few_shot:
        examples = select_few_shot([p for p in train if p["marked"]], args.few_shot, seed=13)
        print(f"Few-shot: {len(examples)} training examples ({args.few_shot} per label)")

    # ---------------- device ----------------
    if torch.cuda.is_available():
        device = torch.device("cuda")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        gpu = torch.cuda.get_device_name(0)
    else:
        device = torch.device("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                              else "cpu")
        amp_dtype = None
        gpu = device.type
        print("WARNING: no CUDA GPU. This will be very slow; use Google Colab or the cluster for real runs.")
    use_amp = amp_dtype is not None

    # ---------------- model ----------------
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    load_kwargs = {}
    if args.load_4bit:
        if device.type != "cuda":
            print("Error: --load-4bit needs a CUDA GPU.", file=sys.stderr)
            return 1
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=amp_dtype)
        load_kwargs["device_map"] = {"": 0}
    weight_dtype = amp_dtype if use_amp else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=weight_dtype, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=weight_dtype, **load_kwargs)
    if not args.load_4bit:
        # explicit dtype too: some library versions ignore the dtype argument and load float32
        model.to(device=device, dtype=weight_dtype)
    n_total = sum(p.numel() for p in model.parameters())

    def autocast():
        """Return a mixed-precision autocast context on CUDA, or a disabled one otherwise."""
        if use_amp:
            return torch.autocast(device_type="cuda", dtype=amp_dtype)
        return torch.autocast(device_type="cpu", enabled=False)

    # settings a saved checkpoint must match before a rerun may continue from it
    ck_settings = {"model": args.model, "few_shot": args.few_shot, "prompt": args.prompt,
                   "prompt_version": PROMPT_VERSION, "max_new_tokens": args.max_new_tokens,
                   "test_file": test_file.name, "test_limit": args.test_limit, "seed": args.seed}

    # ---------------- batched generation ----------------
    @torch.no_grad()
    def predict(pairs, few_examples, checkpoint=None):
        """Generate and parse answers for pairs in batches, resuming from and saving to checkpoint if given.

        Returns ({instance_id: (raw, label, error, skipped)}, seconds spent).
        """
        model.eval()
        model.config.use_cache = True
        tok.padding_side = "left"
        out = {}
        for p in pairs:
            if not p["marked"]:
                out[p["instance_id"]] = (None, None, f"skipped: {p.get('error')}", True)
        prior_time, n_prev, ck = 0.0, 0, None
        if checkpoint is not None:
            wanted = {p["instance_id"] for p in pairs if p["marked"]}
            lines = []
            if checkpoint.exists():
                with open(checkpoint, encoding="utf-8") as f:
                    for line in f:
                        try:
                            lines.append(json.loads(line))
                        except json.JSONDecodeError:
                            break                      # a line cut off by the interruption: stop there
            if lines and lines[0].get("_settings") == ck_settings:
                for r in lines[1:]:
                    if r.get("instance_id") in wanted:
                        out[r["instance_id"]] = (r["raw"], r["label"], r["error"], False)
                        prior_time += r.get("sec", 0.0)
                n_prev = sum(1 for r in lines[1:] if r.get("instance_id") in wanted)
                print(f"    resuming: {n_prev} test pairs already predicted, continuing with the rest", flush=True)
                ck = open(checkpoint, "w", encoding="utf-8")     # rewrite cleanly (drops a cut-off last line)
                ck.write(json.dumps({"_settings": ck_settings}) + "\n")
                for r in lines[1:]:
                    if r.get("instance_id") in wanted:
                        ck.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                if lines:
                    print("    note: the saved answers were made with other settings; starting over", flush=True)
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                ck = open(checkpoint, "w", encoding="utf-8")
                ck.write(json.dumps({"_settings": ck_settings}) + "\n")
            ck.flush()
        usable = [p for p in pairs if p["marked"] and p["instance_id"] not in out]
        prompts = [chat_text(tok, messages_for(p, args.prompt, few_examples)) for p in usable]
        lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in prompts]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        done = 0
        oom_error = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
        # longest prompts first, so a memory problem shows up in the first minute, not at the end
        order = sorted(range(len(usable)), key=lambda i: lengths[i], reverse=True)
        bs, pos, next_report = args.eval_batch_size, 0, 400
        while pos < len(order):
            idx = order[pos: pos + bs]
            t_batch = time.time()
            try:
                enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
                enc = {k: enc[k].to(device) for k in ("input_ids", "attention_mask")}
                with autocast():
                    gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            except oom_error:
                if bs == 1:
                    raise
                enc = gen = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f"    note: GPU memory was full, continuing with batches of {bs}", flush=True)
                continue
            sec = (time.time() - t_batch) / len(idx)
            for i, raw in zip(idx, texts):
                label, error = parse_answer(raw)
                out[usable[i]["instance_id"]] = (raw, label, error, False)
                if ck is not None:
                    ck.write(json.dumps({"instance_id": usable[i]["instance_id"], "raw": raw, "label": label,
                                         "error": error, "sec": round(sec, 4)}, ensure_ascii=False) + "\n")
            if ck is not None:
                ck.flush()
                os.fsync(ck.fileno())          # make sure it is really on disk (or Google Drive)
            pos += len(idx)
            done = pos
            if done >= next_report or done == len(order):
                print(f"    predicted {n_prev + done}/{n_prev + len(usable)}", flush=True)
                next_report += 400
        if ck is not None:
            ck.close()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return out, prior_time + (time.time() - t0)

    def score(pairs, out):
        """Micro P/R/F1 of the answers in out (invalid counts as negative), plus the share of valid answers."""
        gold = [p["label"] for p in pairs]
        pred = [out[p["instance_id"]][1] or "negative" for p in pairs]
        m = team_eval.micro_scores(gold, pred)
        asked = [out[p["instance_id"]] for p in pairs if not out[p["instance_id"]][3]]
        m["validity"] = sum(o[1] is not None for o in asked) / max(1, len(asked))
        return m

    # ---------------- training ----------------
    history, best = [], {"f1": -1.0, "epoch": 0, "state": None}
    train_time, n_trainable, skipped_long, n_examples_epoch = 0.0, 0, 0, 0
    adapter_dir = Path(args.out_dir) / args.run_id
    if args.epochs > 0:
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        if args.load_4bit:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_ckpt)
        elif args.grad_ckpt:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        try:
            lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                              target_modules="all-linear", task_type="CAUSAL_LM")
            model = get_peft_model(model, lcfg)
        except (ValueError, TypeError):
            lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                              "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
            model = get_peft_model(model, lcfg)
        for p in model.parameters():          # keep trainable weights in fp32 (stable with fp16 autocast)
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"LoRA: {n_trainable:,} trainable parameters ({100 * n_trainable / n_total:.2f}% of {n_total:,})")

        # tokenize every training pair once
        print(f"Tokenizing {len(train)} training pairs ...", flush=True)
        end_id = tok.eos_token_id
        cache = {}
        for p in train:
            if not p["marked"]:
                continue
            prompt_ids = tok(chat_text(tok, messages_for(p, args.prompt)), add_special_tokens=False)["input_ids"]
            ans_ids = tok(answer_text(p["label"]), add_special_tokens=False)["input_ids"] + [end_id]
            cache[p["instance_id"]] = encode_example(prompt_ids, ans_ids, args.max_len)
        skipped_long = sum(v is None for v in cache.values())
        if skipped_long:
            print(f"Note: {skipped_long} training pairs are longer than --max-len {args.max_len} and are skipped")
        usable_train = [p for p in train if cache.get(p["instance_id"]) is not None]

        def epoch_items(epoch):
            """Return the encoded training examples for one epoch (fresh negatives, capped by --max-train)."""
            sample = epoch_sample(usable_train, args.neg_ratio, seed=args.seed * 1000 + epoch)
            if args.max_train:
                sample = sample[: args.max_train]
            return [cache[p["instance_id"]] for p in sample]

        n_examples_epoch = len(epoch_items(1))
        steps_per_epoch = math.ceil(n_examples_epoch / (args.batch_size * args.grad_accum))
        total_steps = steps_per_epoch * args.epochs
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
        print(f"Training: {n_examples_epoch} examples per epoch, {steps_per_epoch} optimizer steps per epoch, "
              f"up to {args.epochs} epochs")

        bad = 0
        t_train = time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            model.config.use_cache = False
            tok.padding_side = "right"
            items = epoch_items(epoch)
            running, n_loss, step = 0.0, 0, 0
            t_epoch = time.time()
            opt.zero_grad()
            for b in range(0, len(items), args.batch_size):
                chunk = items[b: b + args.batch_size]
                ids = torch.tensor(pad_right([c[0] for c in chunk], tok.pad_token_id), device=device)
                labels = torch.tensor(pad_right([c[1] for c in chunk], IGNORE_INDEX), device=device)
                mask = torch.tensor(pad_right([[1] * len(c[0]) for c in chunk], 0), device=device)
                with autocast():
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / args.grad_accum
                scaler.scale(loss).backward()
                running += loss.item() * args.grad_accum
                n_loss += 1
                last = b + args.batch_size >= len(items)
                if n_loss % args.grad_accum == 0 or last:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad()
                    step += 1
                    if step % 25 == 0 or step == steps_per_epoch:
                        el = time.time() - t_epoch
                        eta = el / step * (steps_per_epoch - step) / 60
                        print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {running / n_loss:.4f} "
                              f"({el / 60:.1f} min, about {eta:.1f} min left in this epoch)", flush=True)
            print(f"  validating on {len(val)} pairs ...", flush=True)
            out_val, _ = predict(val, [])
            vm = score(val, out_val)
            history.append({"epoch": epoch, "train_loss": running / max(1, n_loss), "val_p": vm["precision"],
                            "val_r": vm["recall"], "val_f1": vm["f1"], "val_validity": vm["validity"],
                            "epoch_minutes": (time.time() - t_epoch) / 60})
            print(f"epoch {epoch}: loss {running / max(1, n_loss):.4f} | validation P/R/F1 "
                  f"{vm['precision']:.4f}/{vm['recall']:.4f}/{vm['f1']:.4f} | valid answers {vm['validity']:.1%}")
            if vm["f1"] > best["f1"]:
                best = {"f1": vm["f1"], "epoch": epoch,
                        "state": {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}}
                adapter_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(adapter_dir))
                bad = 0
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"Early stopping after epoch {epoch}")
                    break
        train_time = time.time() - t_train
        set_peft_model_state_dict(model, best["state"])
        if not args.load_4bit and not args.no_test:
            try:
                model = model.merge_and_unload()    # same weights, faster generation
            except Exception as e:                 # keep the unmerged model if merging isn't possible
                print(f"Note: could not merge the LoRA weights ({e}); predicting with the adapter attached")
        print(f"Best epoch {best['epoch']} (validation F1 {best['f1']:.4f}); adapter saved in {adapter_dir}")
    else:
        print(f"Evaluating the base model without training (few-shot = {args.few_shot})")
        if args.no_test:
            out_val, _ = predict(val, examples)
            vm = score(val, out_val)
            history.append({"epoch": 0, "val_p": vm["precision"], "val_r": vm["recall"], "val_f1": vm["f1"],
                            "val_validity": vm["validity"]})
            print(f"validation P/R/F1 {vm['precision']:.4f}/{vm['recall']:.4f}/{vm['f1']:.4f} | "
                  f"valid answers {vm['validity']:.1%}")

    # ---------------- logs ----------------
    log_dir = REPO / "results" / "llm_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": args.run_id, "backend": "hf-lora" if args.epochs > 0 else "hf", "model": args.model,
        "few_shot": args.few_shot, "prompt_version": PROMPT_VERSION, "prompt_style": args.prompt,
        "split": "validation" if args.no_test else "test", "seed": args.seed, "smoke": smoke,
        "data_file": rel(test_file), "train_file": rel(train_file), "val_file": rel(Path(args.val_file)),
        "train_ids": args.train_ids,
        "hyperparameters": {k: getattr(args, k) for k in ("epochs", "lr", "batch_size", "grad_accum", "max_len",
                                                         "neg_ratio", "lora_r", "lora_alpha", "lora_dropout",
                                                         "warmup", "patience", "load_4bit", "max_new_tokens")},
        "few_shot_examples": [{k: e[k] for k in ("instance_id", "label", "marked", "e1_text", "e2_text")}
                              for e in examples],
    }
    train_summary = {
        "run_id": args.run_id, "model": args.model, "gpu": gpu, "n_total_params": n_total,
        "n_trainable_params": n_trainable, "n_train_pairs": len(train), "n_examples_per_epoch": n_examples_epoch,
        "skipped_too_long": skipped_long, "n_val": len(val), "best_epoch": best["epoch"],
        "best_val_f1": best["f1"] if args.epochs > 0 else (history[0]["val_f1"] if history else None),
        "history": history, "train_time_min": train_time / 60,
    }

    if args.no_test:
        (log_dir / f"{args.run_id}.train.json").write_text(json.dumps(train_summary, indent=2))
        (log_dir / f"{args.run_id}.config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
        print(f"Tuning run done (no test predictions). Summary: {rel(log_dir / (args.run_id + '.train.json'))}")
        return 0

    print(f"Predicting {len(test)} test pairs ...", flush=True)
    checkpoint = Path(args.checkpoint_dir) / f"{args.run_id}.partial.jsonl" if args.epochs == 0 else None
    out_test, infer_time = predict(test, examples, checkpoint)
    per_pair = infer_time / max(1, sum(1 for p in test if p["marked"]))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(log_dir / f"{args.run_id}.jsonl", "w", encoding="utf-8") as f:
        for p in test:
            raw, label, error, skipped = out_test[p["instance_id"]]
            f.write(json.dumps({"instance_id": p["instance_id"], "gold": p["label"], "pred": label or "negative",
                                "valid": label is not None, "error": error, "skipped": skipped, "raw": raw,
                                "seconds": 0.0 if skipped else round(per_pair, 4), "time": now},
                               ensure_ascii=False) + "\n")
    tm = score(test, out_test)
    train_summary.update({"test_inference_time_sec": infer_time, "test_validity": tm["validity"]})
    (log_dir / f"{args.run_id}.train.json").write_text(json.dumps(train_summary, indent=2))
    (log_dir / f"{args.run_id}.config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    out_dir = REPO / ("results/llm_dryrun" if smoke else "preds")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"llm_{args.run_id}.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for p in test:
            w.writerow([p["instance_id"], p["label"], out_test[p["instance_id"]][1] or "negative", "llm", args.run_id])

    if checkpoint is not None and checkpoint.exists():
        checkpoint.unlink()                    # complete: the saved partial answers are no longer needed
    counts = Counter(out_test[p["instance_id"]][1] or "negative" for p in test)
    print("=" * 66)
    print(f"Wrote {rel(out_path)} ({len(test)} rows)")
    print(f"Valid answers: {tm['validity']:.1%} | test inference {infer_time:.1f} s ({per_pair:.3f} s per pair)")
    print("Predicted labels: " + ", ".join(f"{k} {v}" for k, v in counts.most_common()))
    if args.epochs > 0:
        print(f"Training time: {train_time / 60:.1f} min on {gpu}")
    if smoke:
        print(f"\nScore it:  python eval/evaluate.py {rel(out_path)} --instances {rel(test_file)} --allow-partial")
    else:
        print(f"\nScore it:  python eval/evaluate.py {rel(out_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
