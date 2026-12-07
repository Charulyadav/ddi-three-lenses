"""Tests for the LLM pipeline. Run from the repo root:
    python -m unittest discover -s methods/llm -v
"""
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backends  # noqa: E402
import data  # noqa: E402
import run_llm  # noqa: E402
from parsing import parse_answer  # noqa: E402
from prompting import LABELS, build_messages, mark_pair, select_few_shot  # noqa: E402

S = "Ketoconazole increases the blood levels of midazolam."


def quiet(fn, *a):
    """Call fn(*a) with stdout and stderr captured; return (result, stdout text, stderr text)."""
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
        code = fn(*a)
    return code, out.getvalue(), err.getvalue()


class TestMarking(unittest.TestCase):
    """Tests for mark_pair(): <DRUG1>/<DRUG2> tagging and invalid spans."""
    def test_basic(self):
        self.assertEqual(mark_pair(S, (0, 12), (43, 52)),
                         "<DRUG1>Ketoconazole</DRUG1> increases the blood levels of <DRUG2>midazolam</DRUG2>.")

    def test_drug2_before_drug1(self):
        self.assertEqual(mark_pair(S, (43, 52), (0, 12)),
                         "<DRUG2>Ketoconazole</DRUG2> increases the blood levels of <DRUG1>midazolam</DRUG1>.")

    def test_adjacent_spans(self):
        self.assertEqual(mark_pair("AB", (0, 1), (1, 2)), "<DRUG1>A</DRUG1><DRUG2>B</DRUG2>")

    def test_overlap_and_out_of_range_fail(self):
        with self.assertRaises(ValueError):
            mark_pair(S, (0, 12), (5, 20))
        with self.assertRaises(ValueError):
            mark_pair(S, (0, 12), (50, 99))


class TestParsing(unittest.TestCase):
    """Tests for parse_answer() on valid and invalid model answers."""
    def test_valid_answers(self):
        for raw in ['{"label": "mechanism"}', '```json\n{"label": "mechanism"}\n```',
                    'Answer: {"label": "mechanism"} done', '{"label": " Mechanism "}',
                    '{"label": "mechanism", "reason": "levels"}']:
            self.assertEqual(parse_answer(raw), ("mechanism", None), raw)

    def test_invalid_answers(self):
        cases = {
            '{"label": "pharmacokinetic"}': "label not allowed",
            '{"label": "advice"}': "label not allowed",
            '{"answer": "effect"}': "label not allowed",
            "I think it's mechanism": "no JSON object",
            "": "empty",
            None: "empty",
        }
        for raw, reason in cases.items():
            label, err = parse_answer(raw)
            self.assertIsNone(label, raw)
            self.assertIn(reason, err)


class TestPrompts(unittest.TestCase):
    """Tests for building zero-shot and few-shot messages and choosing few-shot examples."""
    def test_zero_shot_messages(self):
        m = build_messages({"marked": "<DRUG1>a</DRUG1> b <DRUG2>c</DRUG2>", "e1_text": "a", "e2_text": "c"})
        self.assertEqual([x["role"] for x in m], ["system", "user"])
        self.assertIn("<DRUG1>a</DRUG1>", m[-1]["content"])
        self.assertIn("DRUG1: a\nDRUG2: c", m[-1]["content"])

    def test_few_shot_messages(self):
        ex = [{"marked": "x", "label": "effect"}, {"marked": "y", "label": "int"}]
        m = build_messages({"marked": "z"}, ex)
        self.assertEqual([x["role"] for x in m], ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(m[2]["content"], '{"label": "effect"}')

    def test_few_shot_selection_is_fixed_and_balanced(self):
        train = [{"instance_id": f"id{i}", "label": LABELS[i % 5], "sentence": "s" * (50 + i)} for i in range(100)]
        a = select_few_shot(train, per_label=2, seed=13)
        b = select_few_shot(train, per_label=2, seed=13)
        self.assertEqual([x["instance_id"] for x in a], [x["instance_id"] for x in b])
        self.assertEqual(sorted(x["label"] for x in a), sorted(LABELS * 2))

    def test_few_shot_needs_every_label(self):
        with self.assertRaises(ValueError):
            select_few_shot([{"instance_id": "a", "label": "effect", "sentence": "s"}])


class TestDataLayouts(unittest.TestCase):
    """Tests that data.py reads different record layouts and marks the drugs correctly."""
    def check(self, rec, e1="Ketoconazole", e2="midazolam"):
        """Convert rec with to_pair, check both drug names and tags, and return the pair."""
        p = data.to_pair(rec)
        self.assertEqual((p["e1_text"], p["e2_text"]), (e1, e2))
        self.assertIn(f"<DRUG1>{e1}</DRUG1>", p["marked"])
        self.assertIn(f"<DRUG2>{e2}</DRUG2>", p["marked"])
        return p

    def test_flat_end_exclusive(self):
        self.check({"instance_id": "x", "label": "MECHANISM", "sentence": S,
                    "e1_start": 0, "e1_end": 12, "e2_start": 43, "e2_end": 52})

    def test_flat_end_inclusive_is_fixed_with_text(self):
        self.check({"instance_id": "x", "label": "mechanism", "text": S, "e1_text": "Ketoconazole",
                    "e1_start": 0, "e1_end": 11, "e2_text": "midazolam", "e2_start": 43, "e2_end": 51})

    def test_nested_dicts_with_offsets(self):
        self.check({"id": "x", "label": "mechanism", "sentence": S,
                    "e1": {"text": "Ketoconazole", "offsets": [0, 12]},
                    "e2": {"text": "midazolam", "char_offset": "43-51", "offsets": "43-51"}})

    def test_names_only_are_searched(self):
        self.check({"instance_id": "x", "label": "mechanism", "sentence": S,
                    "drug1": "Ketoconazole", "drug2": "midazolam"})

    def test_marker_text_field(self):
        self.check({"instance_id": "x", "label": "mechanism",
                    "marked_text": "[E1]Ketoconazole[/E1] increases the blood levels of [E2]midazolam[/E2]."})

    def test_real_record_drug_in_two_pieces(self):
        # DDI-DrugBank.d675.s2.p3, as stored in data/processed/ddi_test_instances.jsonl
        rec = {"instance_id": "DDI-DrugBank.d675.s2.p3", "split": "test", "label": "negative",
               "sentence": "Examples of some of the more potent CYP 3A4 inhibitors include macrolide antibiotics "
                           "(e.g., erythromycin, troleandomycin, clarithromycin), HIV protease or reverse "
                           "transcriptase inhibitors (e.g., ritonavir, indinavir, nelfinavir, delavirdine) or azole "
                           "antifungals (e.g., ketoconazole, itraconazole, voriconazole). ",
               "e1": {"text": "macrolide antibiotics", "type": "group", "offsets": [[63, 84]]},
               "e2": {"text": "HIV protease inhibitors", "type": "group", "offsets": [[139, 151], [177, 187]]}}
        p = data.to_pair(rec)
        self.assertIn("<DRUG1>macrolide antibiotics</DRUG1>", p["marked"])
        self.assertIn("<DRUG2>HIV protease or reverse transcriptase inhibitors</DRUG2>", p["marked"])
        self.assertEqual(p["e2_text"], "HIV protease inhibitors")

    def test_real_record_drugs_sharing_words(self):
        # DDI-DrugBank.d736.s8.p0: both groups end in "adrenergic blocking drugs"
        rec = {"instance_id": "DDI-DrugBank.d736.s8.p0", "label": "negative",
               "sentence": "Potentiation occurs with ganglionic or peripheral adrenergic blocking drugs.",
               "e1": {"text": "ganglionic adrenergic blocking drugs", "offsets": [[25, 35], [50, 75]]},
               "e2": {"text": "peripheral adrenergic blocking drugs", "offsets": [[39, 75]]}}
        p = data.to_pair(rec)
        self.assertEqual(p["marked"], "Potentiation occurs with <DRUG1>ganglionic</DRUG1> or "
                                      "<DRUG2>peripheral adrenergic blocking drugs</DRUG2>.")
        self.assertEqual(p["e1_text"], "ganglionic adrenergic blocking drugs")

    def test_unknown_layout_lists_fields(self):
        with self.assertRaises(data.DataFormatError) as cm:
            data.to_pair({"instance_id": "x", "label": "effect", "foo": 1})
        self.assertIn("Fields found", str(cm.exception))

    def test_unmarkable_records_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            recs = [{"instance_id": "a", "label": "effect", "sentence": S, "e1_start": 0, "e1_end": 12,
                     "e2_start": 43, "e2_end": 52},
                    {"instance_id": "b", "label": "negative", "sentence": S, "e1_start": 0, "e1_end": 12,
                     "e2_start": 5, "e2_end": 20}]
            path.write_text("\n".join(json.dumps(r) for r in recs))
            pairs, problems = data.load_pairs(path)
            self.assertEqual(len(pairs), 2)
            self.assertIsNone(pairs[1]["marked"])
            self.assertEqual(len(problems), 1)


class TestBackends(unittest.TestCase):
    """Tests for the API backends: errors, request format and blocked answers (no network calls)."""
    def test_unknown_backend(self):
        with self.assertRaises(backends.BackendError):
            backends.make_backend("nope")

    def test_gemini_needs_key_and_model(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(backends.BackendError):
                backends.make_backend("gemini", "some-model")
            with self.assertRaises(backends.BackendError):
                backends.make_backend("gemini", None)

    def test_gemini_request_format(self):
        sent = {}

        def fake_post(url, payload, headers, **_):
            """Stand-in for _post_json: record the request and return a fixed Gemini response."""
            sent.update(url=url, payload=payload, headers=headers)
            return {"candidates": [{"content": {"parts": [{"text": '{"label": "effect"}'}]}}]}

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), mock.patch.object(backends, "_post_json", fake_post):
            b = backends.make_backend("gemini", "my-model")
            out = b.generate(build_messages({"marked": "z"}, [{"marked": "x", "label": "int"}]))
        self.assertEqual(out, '{"label": "effect"}')
        self.assertIn("models/my-model:generateContent", sent["url"])
        self.assertEqual(sent["headers"]["x-goog-api-key"], "k")
        self.assertIn("systemInstruction", sent["payload"])
        self.assertEqual([c["role"] for c in sent["payload"]["contents"]], ["user", "model", "user"])
        self.assertEqual(sent["payload"]["generationConfig"]["temperature"], 0.0)

    def test_openai_request_format(self):
        sent = {}

        def fake_post(url, payload, headers, **_):
            """Stand-in for _post_json: record the request and return a fixed OpenAI response."""
            sent.update(url=url, payload=payload, headers=headers)
            return {"choices": [{"message": {"content": '{"label": "int"}'}}]}

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k"}), mock.patch.object(backends, "_post_json", fake_post):
            out = backends.make_backend("openai", "m").generate(build_messages({"marked": "z"}))
        self.assertEqual(out, '{"label": "int"}')
        self.assertTrue(sent["url"].endswith("/chat/completions"))
        self.assertEqual(sent["payload"]["messages"][0]["role"], "system")

    def test_blocked_gemini_answer_is_just_invalid(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
                mock.patch.object(backends, "_post_json", lambda *a, **k: {"promptFeedback": {}}):
            out = backends.make_backend("gemini", "m").generate(build_messages({"marked": "z"}))
        self.assertEqual(parse_answer(out)[0], None)


class TestEndToEnd(unittest.TestCase):
    """End-to-end tests of run_llm.py with the dummy backend on a small instance file."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        recs = []
        for i, (lab, s, a, b) in enumerate([
            ("mechanism", S, "Ketoconazole", "midazolam"),
            ("advise", "Aspirin should be used with caution with warfarin.", "Aspirin", "warfarin"),
            ("negative", "Patients received ibuprofen or naproxen.", "ibuprofen", "naproxen"),
            ("int", "Interactions between phenytoin and digoxin occur.", "phenytoin", "digoxin"),
            ("effect", "Alcohol may enhance the effect of diazepam.", "Alcohol", "diazepam"),
        ] * 4):
            i1 = s.index(a)
            i2 = s.index(b)
            recs.append({"instance_id": f"DDI-DrugBank.d{i}.s0.p0", "label": lab, "sentence": s,
                         "e1_start": i1, "e1_end": i1 + len(a), "e2_start": i2, "e2_end": i2 + len(b)})
        self.inst = self.root / "test_instances.jsonl"
        self.inst.write_text("\n".join(json.dumps(r) for r in recs))
        self.n = len(recs)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dummy_run_writes_team_format_and_resumes(self):
        argv = ["--backend", "dummy", "--run-id", "e2e-dummy", "--test-file", str(self.inst),
                "--train-file", str(self.inst), "--few-shot", "1"]
        with mock.patch.object(run_llm, "REPO", self.root):
            code, out, err = quiet(run_llm.main, argv)
            self.assertEqual(code, 0, err)
            pred_file = self.root / "results" / "llm_dryrun" / "llm_e2e-dummy.csv"
            self.assertTrue(pred_file.exists())
            log = (self.root / "results" / "llm_logs" / "e2e-dummy.jsonl").read_text().splitlines()
            self.assertEqual(len(log), self.n)
            code, out, _ = quiet(run_llm.main, argv)
            self.assertIn("0 to go", out)

        eval_path = HERE.parents[1] / "eval" / "evaluate.py"
        if not eval_path.exists():
            self.skipTest("eval/evaluate.py not found")
        spec = importlib.util.spec_from_file_location("team_eval", eval_path)
        ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev)
        df, warnings = ev.load_predictions([str(pred_file)])
        gold, _ = ev.load_instances(self.inst)
        _, problems, _ = ev.attach_gold(df, gold)
        self.assertEqual(problems, [])
        self.assertEqual(warnings, [])

    def test_bad_run_id_is_rejected(self):
        code, _, err = quiet(run_llm.main, ["--run-id", "Zero Shot", "--test-file", str(self.inst)])
        self.assertEqual(code, 1)
        self.assertIn("--run-id", err)


if __name__ == "__main__":
    unittest.main()
