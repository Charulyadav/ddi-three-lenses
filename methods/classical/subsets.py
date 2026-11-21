"""Test-set subsets used for error analysis (Day 5) and the cross-method comparison (Day 6).

test_subsets(test, parsed) -> (dict name -> predicate(instance_id), long_sentence_cutoff)
  test   : {instance_id: row of data/processed/ddi_test_instances.jsonl}
  parsed : {instance_id: row of methods/classical/cache/test_parsed.jsonl}
"""
from features import NEGATION


def test_subsets(test, parsed):
    lengths = sorted(len(p["tokens"]) for p in parsed.values())
    long_cut = lengths[int(0.75 * len(lengths))]
    subsets = {
        "all": lambda i: True,
        "negation in sentence": lambda i: bool(set(parsed[i]["lemmas"]) & NEGATION),
        "no negation": lambda i: not (set(parsed[i]["lemmas"]) & NEGATION),
        ">= 2 other drugs in sentence": lambda i: parsed[i]["tokens"].count("drug0") >= 2,
        "no other drugs": lambda i: parsed[i]["tokens"].count("drug0") == 0,
        f"long sentence (> {long_cut} tokens, top 25%)": lambda i: len(parsed[i]["tokens"]) > long_cut,
        "drugs far apart (> 10 tokens between)": lambda i: len(parsed[i]["between"]) > 10,
        "DrugBank": lambda i: test[i]["source"] == "DrugBank",
        "MedLine": lambda i: test[i]["source"] == "MedLine",
    }
    return subsets, long_cut
