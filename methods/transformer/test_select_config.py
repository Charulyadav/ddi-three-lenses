"""Tests for select_config.py. Run: python -m unittest discover -s methods/transformer -v"""
import csv
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from select_config import best_run, final_run_id, load_runs, promote, seed_command  # noqa: E402


def write_log(folder, tag, lr, f1s, bs=16, cw="balanced"):
    """Write a fake tuning log with the given settings and per-epoch validation F1. Returns its run ID."""
    run_id = f"{tag}_bioclinical-modernbert_markers_seed1"
    history = [{"epoch": i + 1, "train_loss": 0.1, "val_p": f - 0.05, "val_r": f + 0.05, "val_f1": f}
               for i, f in enumerate(f1s)]
    best = max(range(len(f1s)), key=lambda i: f1s[i])
    log = {"run_id": run_id, "best_epoch": best + 1, "best_val_f1": f1s[best], "history": history,
           "train_time_min": 30.0,
           "args": {"model": "bioclinical-modernbert", "input": "markers", "tag": tag, "lr": lr,
                    "batch_size": bs, "epochs": 5, "patience": 2, "max_len": 512, "class_weight": cw}}
    with open(os.path.join(folder, f"{run_id}.json"), "w", encoding="utf-8") as f:
        json.dump(log, f)
    return run_id


class TestSelect(unittest.TestCase):
    """Tests for picking, renaming and promoting the best tuning run."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = os.path.join(self.tmp.name, "logs")
        os.makedirs(self.logs)

    def tearDown(self):
        self.tmp.cleanup()

    def test_picks_highest_validation_f1(self):
        write_log(self.logs, "tune-lr2e-5-bs16", 2e-5, [0.60, 0.70, 0.72])
        write_log(self.logs, "tune-lr3e-5-bs16", 3e-5, [0.65, 0.78, 0.76])
        write_log(self.logs, "tune-lr5e-5-bs16", 5e-5, [0.66, 0.74])
        best = best_run(load_runs(self.logs))
        self.assertEqual(best["lr"], 3e-5)
        self.assertEqual(best["best_epoch"], 2)
        self.assertAlmostEqual(best["val_p"], 0.73)

    def test_tie_prefers_fewer_epochs(self):
        write_log(self.logs, "tune-a", 2e-5, [0.5, 0.6, 0.8])
        write_log(self.logs, "tune-b", 3e-5, [0.5, 0.8])
        self.assertEqual(best_run(load_runs(self.logs))["tag"], "tune-b")

    def test_final_run_id_drops_tag(self):
        write_log(self.logs, "tune-lr3e-5-bs16", 3e-5, [0.7])
        run = load_runs(self.logs)[0]
        self.assertEqual(final_run_id(run), "bioclinical-modernbert_markers_seed1")
        self.assertIn("--seed 2", seed_command(run, 2))
        self.assertIn("--lr 3e-05", seed_command(run, 2))

    def test_promote_renames_run(self):
        run_id = write_log(self.logs, "tune-lr3e-5-bs16", 3e-5, [0.7])
        tuning_preds = os.path.join(self.tmp.name, "preds_tuning")
        os.makedirs(tuning_preds)
        with open(os.path.join(tuning_preds, f"transformer_{run_id}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["instance_id", "gold", "pred", "method", "run_id"])
            w.writerow(["DDI-DrugBank.d1.s0.p0", "effect", "effect", "transformer", run_id])
        preds = os.path.join(self.tmp.name, "preds")
        final_logs = os.path.join(self.tmp.name, "final_logs")
        dst = promote(load_runs(self.logs)[0], tuning_preds, preds, self.logs, final_logs)
        self.assertTrue(dst.endswith("transformer_bioclinical-modernbert_markers_seed1.csv"))
        with open(dst, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[0]["run_id"], "bioclinical-modernbert_markers_seed1")
        with open(os.path.join(final_logs, "bioclinical-modernbert_markers_seed1.json"), encoding="utf-8") as f:
            log = json.load(f)
        self.assertEqual(log["promoted_from"], run_id)


if __name__ == "__main__":
    unittest.main()
