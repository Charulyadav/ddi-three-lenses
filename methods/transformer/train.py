"""Fine-tune a transformer encoder for DDI pair classification and write team-format predictions.

Classification uses the concatenated embeddings at the two start tokens:
[E1] and [E2] in markers mode, DRUG1 and DRUG2 in placeholder mode.

Examples (run from the repo root):
  # quick pipeline check
  python methods/transformer/train.py --model bioclinical-modernbert --epochs 1 --max_train 2000 --tag smoke
  # learning curve point: Pavani's shared 25% subset, seed 1 (pairs in validation docs are dropped)
  python methods/transformer/train.py --model bioclinical-modernbert --lc_pct 25

The shared validation split data/splits/val_docs.txt is used by default.
"""
import argparse
import copy
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import (L2I, LABELS, MARKERS, PLACEHOLDERS, POSITIVE, LengthGroupedSampler,  # noqa: E402
                  apply_lc_subset, build_text, class_weights, find_file, lc_file, load_id_file,
                  make_run_id, read_jsonl, split_train_val)

DEFAULT_VAL_FILE = "data/splits/val_docs.txt"

MODELS = {
    "bert": "bert-base-cased",
    "biobert": "dmis-lab/biobert-base-cased-v1.2",
    "modernbert": "answerdotai/ModernBERT-base",
    "bioclinical-modernbert": "thomas-sounack/BioClinical-ModernBERT-base",
}
POS_IDS = [L2I[l] for l in POSITIVE]


def set_seed(seed):
    """Seed Python, NumPy and PyTorch (CPU and all GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(insts, tok, mode, max_len):
    """Tokenize instances into (ids, pos1, pos2, label) items, with the positions of the two start tokens.
    Returns the items and how many lost a target drug to truncation (those use position 0)."""
    start1, start2 = ("[E1]", "[E2]") if mode == "markers" else ("DRUG1", "DRUG2")
    id1, id2 = tok.convert_tokens_to_ids(start1), tok.convert_tokens_to_ids(start2)
    items, lost = [], 0
    for inst in insts:
        ids = tok(build_text(inst, mode), truncation=True, max_length=max_len)["input_ids"]
        if id1 not in ids or id2 not in ids:
            lost += 1  # a target drug was cut off by truncation; fall back to position 0
        p1 = ids.index(id1) if id1 in ids else 0
        p2 = ids.index(id2) if id2 in ids else 0
        items.append((ids, p1, p2, L2I[inst["label"]]))
    return items, lost


def make_collate(pad_id):
    """Build a collate function that pads a batch with pad_id."""
    def collate(batch):
        """Pad a batch into tensors: (input ids, attention mask, pos1, pos2, labels)."""
        n = max(len(b[0]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, (x, _, _, _) in enumerate(batch):
            ids[i, : len(x)] = torch.tensor(x)
            mask[i, : len(x)] = 1
        p1 = torch.tensor([b[1] for b in batch])
        p2 = torch.tensor([b[2] for b in batch])
        y = torch.tensor([b[3] for b in batch])
        return ids, mask, p1, p2, y
    return collate


class PairClassifier(nn.Module):
    """Transformer encoder plus a linear head on the concatenated embeddings of the two target start tokens."""
    def __init__(self, hf_id, vocab_size, n_labels=len(LABELS), dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_id)
        self.encoder.resize_token_embeddings(vocab_size)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_labels)

    def forward(self, ids, mask, p1, p2):
        """Logits for each pair from the encoder states at positions p1 and p2."""
        h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        rows = torch.arange(h.size(0), device=h.device)
        pair = torch.cat([h[rows, p1], h[rows, p2]], dim=-1)
        return self.head(self.dropout(pair))


def eval_loader(items, collate, batch_size=64):
    """Evaluation loader over items sorted by length (less padding). Returns the loader
    and the original positions, so predictions can be put back in input order."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    loader = DataLoader([items[i] for i in order], batch_size=batch_size, collate_fn=collate)
    return loader, order


@torch.no_grad()
def predict(model, loader_and_order, device, amp_dtype):
    """Predicted label indices for an (eval loader, order) pair, returned in the original input order."""
    loader, order = loader_and_order
    model.eval()
    sorted_preds = []
    for ids, mask, p1, p2, _ in loader:
        ids, mask, p1, p2 = ids.to(device), mask.to(device), p1.to(device), p2.to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(ids, mask, p1, p2)
        sorted_preds.extend(logits.argmax(-1).tolist())
    preds = [0] * len(order)
    for pos, p in zip(order, sorted_preds):
        preds[pos] = p
    return preds


def write_preds(path, insts, preds, run_id):
    """Team-format predictions file: instance_id,gold,pred,method,run_id."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instance_id", "gold", "pred", "method", "run_id"])
        for inst, p in zip(insts, preds):
            w.writerow([inst["instance_id"], inst["label"], LABELS[p], "transformer", run_id])
    return path


def micro_f1(gold, pred):
    """Micro precision, recall and F1 over the four positive classes."""
    p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=POS_IDS, average="micro", zero_division=0)
    return p, r, f


def main():
    """Parse arguments, fine-tune with early stopping on validation F1, and write predictions and the run log."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"one of {list(MODELS)} or a Hugging Face model ID")
    ap.add_argument("--input", choices=["markers", "placeholder"], default="markers")
    ap.add_argument("--train", default=None, help="train instance file (default: data/processed/*train*.jsonl)")
    ap.add_argument("--test", default=None, help="test instance file (default: data/processed/*test*.jsonl)")
    ap.add_argument("--val_file", default=DEFAULT_VAL_FILE,
                    help="shared validation ID file; pass 'none' for the built-in fallback split")
    ap.add_argument("--lc_pct", type=int, choices=[10, 25, 50, 100], default=100,
                    help="learning curve: use Pavani's shared subset data/splits/lc_<pct>_seed<lc_seed>.txt")
    ap.add_argument("--lc_seed", type=int, choices=[1, 2, 3], default=1, help="which shared subset seed")
    ap.add_argument("--lc_dir", default="data/splits")
    ap.add_argument("--max_train", type=int, default=None, help="cap training instances (quick checks only)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2, help="early stopping patience on validation F1")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--class_weight", choices=["balanced", "sqrt", "none"], default="balanced",
                    help="cross-entropy class weights from training label counts")
    ap.add_argument("--group_by_length", action=argparse.BooleanOptionalAction, default=True,
                    help="batch similar-length pairs together for speed (--no-group_by_length to turn off)")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default=None, help="prefix for the run ID, e.g. smoke or lr3e-5")
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--log_dir", default="results/transformer_logs")
    ap.add_argument("--extra_eval", action="append", default=[], metavar="NAME=PATH",
                    help="also predict on this instance file with the final model (e.g. nameswap=data/analysis/"
                         "name_swap_test.jsonl); written to --analysis_dir as transformer_<run_id>_<NAME>.csv")
    ap.add_argument("--analysis_dir", default="preds/transformer_analysis")
    ap.add_argument("--skip_if_done", action="store_true",
                    help="exit if this run's log already exists (resume a sweep after a Colab disconnect)")
    args = ap.parse_args()

    hf_id = MODELS.get(args.model, args.model)
    short = args.model if args.model in MODELS else args.model.split("/")[-1].lower()
    run_id = make_run_id(short, args.input, args.seed, args.lc_pct, args.lc_seed, args.class_weight, args.tag)
    extra = []
    for spec in args.extra_eval:
        name, sep, path = spec.partition("=")
        if not sep or not name or not os.path.exists(path):
            raise SystemExit(f"--extra_eval expects NAME=PATH to an existing file, got: {spec}")
        extra.append((name, path))
    if args.skip_if_done and os.path.exists(os.path.join(args.log_dir, f"{run_id}.json")):
        print(f"skip: {run_id} already finished (log exists in {args.log_dir})")
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Native bf16 needs compute capability 8+ (A100, L4). is_bf16_supported() also returns
        # True on T4/P100 via slow emulation, so check the hardware directly; else use fp16.
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
        print(f"GPU: {torch.cuda.get_device_name(0)} | mixed precision: {amp_dtype}")
    else:
        amp_dtype = None
        print("WARNING: no GPU found, training will be very slow.")

    # ---------- data ----------
    train_all = read_jsonl(args.train or find_file("data/processed/*train*.jsonl"))
    test = read_jsonl(args.test or find_file("data/processed/*test*.jsonl"))
    val_file = None if args.val_file.lower() == "none" else args.val_file
    if val_file and not os.path.exists(val_file):
        raise SystemExit(f"Validation file not found: {val_file} (pass --val_file none for the fallback split)")
    train, val, val_note = split_train_val(train_all, val_file)
    sizes = {"train_after_val_split": len(train)}
    if args.lc_pct < 100:
        path = lc_file(args.lc_pct, args.lc_seed, args.lc_dir)
        lc_ids = load_id_file(path)
        train, dropped = apply_lc_subset(train, lc_ids)
        sizes.update({"lc_file": path, "lc_listed": len(lc_ids), "lc_dropped_in_val_docs": dropped})
        print(f"learning curve: {path} lists {len(lc_ids)} pairs, {dropped} in validation docs dropped, "
              f"{len(train)} used")
    if args.max_train and len(train) > args.max_train:
        train = random.Random(13).sample(train, args.max_train)
    sizes["train_used"] = len(train)
    sizes["train_labels"] = {lab: sum(x["label"] == lab for x in train) for lab in LABELS}
    print(f"run_id={run_id} | model={hf_id} | train={len(train)} val={len(val)} test={len(test)}")
    print(f"train labels: {sizes['train_labels']}")
    print(f"validation: {val_note}")

    tok = AutoTokenizer.from_pretrained(hf_id)
    tok.add_special_tokens({"additional_special_tokens": MARKERS + PLACEHOLDERS})
    tr_items, tr_lost = encode(train, tok, args.input, args.max_len)
    va_items, va_lost = encode(val, tok, args.input, args.max_len)
    te_items, te_lost = encode(test, tok, args.input, args.max_len)
    if tr_lost + va_lost + te_lost:
        print(f"note: target drug truncated in train={tr_lost} val={va_lost} test={te_lost}")

    collate = make_collate(tok.pad_token_id)
    if args.group_by_length:
        sampler = LengthGroupedSampler([len(x[0]) for x in tr_items], args.batch_size, args.seed)
        tr_loader = DataLoader(tr_items, batch_sampler=sampler, collate_fn=collate)
    else:
        tr_loader = DataLoader(tr_items, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    va_loader = eval_loader(va_items, collate)
    te_loader = eval_loader(te_items, collate)

    # ---------- model ----------
    model = PairClassifier(hf_id, len(tok)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    weights = class_weights([y for *_, y in tr_items], args.class_weight)
    print(f"class weights ({args.class_weight}): " + ", ".join(f"{l}={w:.2f}" for l, w in zip(LABELS, weights)))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(tr_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    # ---------- training with early stopping on validation micro F1 ----------
    va_gold = [y for *_, y in va_items]
    best_f1, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for ids, mask, p1, p2, y in tr_loader:
            ids, mask, p1, p2, y = (t.to(device) for t in (ids, mask, p1, p2, y))
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(ids, mask, p1, p2)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        vp, vr, vf = micro_f1(va_gold, predict(model, va_loader, device, amp_dtype))
        history.append({"epoch": epoch, "train_loss": running / len(tr_loader), "val_p": vp, "val_r": vr, "val_f1": vf})
        print(f"epoch {epoch}: loss={running / len(tr_loader):.4f} val P/R/F1={vp:.4f}/{vr:.4f}/{vf:.4f}")
        if vf > best_f1:
            best_f1, best_epoch, bad = vf, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping after epoch {epoch}")
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    # ---------- test predictions (team format) ----------
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()
    te_pred = predict(model, te_loader, device, amp_dtype)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_time = time.time() - t1

    pred_path = write_preds(os.path.join(args.preds_dir, f"transformer_{run_id}.csv"), test, te_pred, run_id)

    # ---------- extra evaluation sets (e.g. name-swapped test set), same final model ----------
    extra_info = {}
    for name, path in extra:
        insts = read_jsonl(path)
        items, lost = encode(insts, tok, args.input, args.max_len)
        preds = predict(model, eval_loader(items, collate), device, amp_dtype)
        out = write_preds(os.path.join(args.analysis_dir, f"transformer_{run_id}_{name}.csv"), insts, preds,
                          f"{run_id}_{name}")
        extra_info[name] = {"path": path, "n": len(insts), "truncated": lost, "pred_file": out}
        print(f"extra eval '{name}': {len(insts)} pairs -> {out}")

    os.makedirs(args.log_dir, exist_ok=True)
    log = {
        "run_id": run_id, "hf_id": hf_id, "args": vars(args), "validation": val_note,
        "n_train": len(train), "n_val": len(val), "n_test": len(test), "n_params": n_params,
        "train_sizes": sizes, "class_weights": dict(zip(LABELS, weights)),
        "best_epoch": best_epoch, "best_val_f1": best_f1, "history": history,
        "train_time_min": train_time / 60, "test_inference_time_sec": infer_time,
        "truncated": {"train": tr_lost, "val": va_lost, "test": te_lost},
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype), "extra_eval": extra_info,
    }
    with open(os.path.join(args.log_dir, f"{run_id}.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"wrote {pred_path} | best val F1={best_f1:.4f} (epoch {best_epoch}) | "
          f"train {train_time / 60:.1f} min | test inference {infer_time:.1f} s")


if __name__ == "__main__":
    main()
