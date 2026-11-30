# Report section: Cross-Method Comparison

Drafted by Pavani for the whole team (Day 7), from the shared Day 6 results:
- `results/comparison/`: significance tests, who gets what right, hard subsets, ensemble (Pavani)
- `results/comparison/errors/`: kinds of errors per method (Tejas)
- `results/comparison/coverage/`: drug coverage and memorization (Charul)
- `results/transformer_analysis/`: 2×2 design, learning curve, name swap (Charul)
- `results/figures/`: combined figures (Charul)

Every number comes from those files. Test scores come from the shared `eval/evaluate.py`, and confidence intervals and tests from `methods/classical/stats.py` (2,000 bootstrap resamples). **Teammates: please check the parts about your method and edit freely.** Section numbering is a placeholder.

---

## W. Cross-Method Comparison

### W.1 Setup

All three methods use the same training data, the same official test set (5,716 pairs, 979 interactions), the same evaluation script, and the same metric: micro F1 over the four interaction types.

We compare the best configuration of each method:
- **classical:** XGBoost with class weighting;
- **transformer:** BioClinical ModernBERT with entity markers, 5 seeds;
- **LLM:** Qwen2.5-1.5B fine-tuned with LoRA, 1 seed.

Significance tests use every transformer seed. Analyses that need one run per method (agreement, error patterns, subsets, ensemble) use the transformer's **median seed** (seed 4, F1 0.790), so that neither its luckiest seed (0.818) nor its unluckiest (0.711) drives the conclusions.

### W.2 Overall results and cost

| Method | Configuration | P | R | micro F1 | Training | Inference (5,716 pairs) |
|---|---|---|---|---|---|---|
| Classical | XGBoost | 0.692 | 0.651 | 0.671 [0.642, 0.696] | 6.4 min, CPU | < 1 s* |
| Classical | Linear SVM | 0.682 | 0.650 | 0.665 [0.639, 0.691] | 7 s, CPU | < 1 s* |
| Transformer | BioClinical ModernBERT, 5 seeds | 0.792 | 0.772 | **0.782 ± 0.044** | 27 min per seed, T4 GPU | 14 s |
| Transformer | BERT-base, 3 seeds | 0.798 | 0.762 | 0.779 ± 0.013 | 19 min per seed, T4 GPU | 8 s |
| LLM | Qwen2.5-1.5B, LoRA fine-tuned | 0.662 | 0.847 | 0.743 [0.720, 0.765] | 123 min, T4 GPU | 29 min |
| LLM | Qwen2.5-1.5B, zero-shot | 0.083 | 0.406 | 0.138 | none | 68 min |
| LLM | Qwen2.5-1.5B, few-shot | 0.059 | 0.337 | 0.101 | none | 10 min (L4 GPU) |

*Table W.1: Test results and cost (`results/master_results.csv`; see `results/figures/fig1_main_results.png`). Square brackets give the 95% bootstrap CI. For the transformers, ± is the standard deviation over seeds. \*Model prediction only; scispaCy parsing adds about 28 s. All runs cost $0 (free CPU, Colab or Kaggle GPUs).*

**Three findings stand out:**
- **Accuracy:** the fine-tuned transformer is the most accurate, followed by the fine-tuned LLM and then the classical models.
- **Cost:** the ranking reverses. The classical models train in seconds to minutes on a CPU. The transformer needs a GPU and about 27 minutes per seed. The fine-tuned LLM needs about 2 hours of training and is more than 100 times slower at prediction than the transformer (29 min vs 14 s).
- **Prompting without training fails** for the 1.5B LLM (F1 0.10–0.14), which makes fine-tuning essential at this model size.

### W.3 Are the differences significant?

| Comparison | F1 difference | Significant (paired bootstrap, p < 0.05)? |
|---|---|---|
| Transformer vs classical | +0.041 to +0.148 (5 seeds) | **Yes, for every seed**, also when whole documents are resampled |
| Fine-tuned LLM vs classical | +0.072 | **Yes** (p < 0.001, also by document) |
| Transformer vs fine-tuned LLM | −0.032 to +0.075 (5 seeds) | **Depends on the seed.** 4 seeds are significantly better and the worst seed is significantly worse. Resampled by document, only 2 of 5 seeds are significantly better. |

*Table W.2: Paired bootstrap tests (`results/comparison/significance.csv`).*

Both neural methods clearly beat the classical baseline. **The ranking between the transformer and the fine-tuned LLM is not stable**: the transformer's seed-to-seed spread (0.711–0.818) is larger than the gap between the two methods. One fine-tuning run is therefore not enough to rank neural models on this dataset, and we report seed means wherever we have them.

### W.4 Different methods, different kinds of errors

| Method | Precision | Recall | Missed interactions | False alarms | Wrong type |
|---|---|---|---|---|---|
| Classical (XGBoost) | 0.692 | 0.651 | 257 | 199 | 85 |
| Transformer (median seed) | 0.817 | 0.764 | 152 | 88 | 79 |
| LLM (fine-tuned) | 0.662 | **0.847** | **66** | **340** | 84 |

*Table W.3: Error kinds (`results/comparison/errors/`). Missed: a real interaction predicted as negative. False alarm: a negative pair predicted as an interaction. Wrong type: an interaction given the wrong label.*

The methods fail in different ways:
- **The fine-tuned LLM has the highest recall** and misses only 66 interactions. But it raises **340 false alarms**, about four times as many as the transformer.
- **41% of the LLM's false alarms (140) come from one pattern:** a negative pair that repeats the drug names of a real interaction elsewhere in the same sentence. The LLM labels 36% of these 390 pairs as interactions, against 8% for XGBoost and 4% for the transformer. It seems to answer about the drug names rather than the marked mentions.
- **Without these 390 pairs**, the LLM and the transformer are almost tied (0.793 vs 0.796). A likely cause, not yet tested, is that LoRA training sampled only about 17% of the training negatives.
- **Wrong-type errors are almost identical across methods** (79–85).

In clinical terms, the LLM's profile (few misses, many false alarms) would cost reviewers time. The classical model's profile (many misses) would let more real interactions through.

### W.5 Which pairs each method gets right

| Pattern on the 979 test interactions | Pairs | Share |
|---|---|---|
| All three right | 578 | 59.0% |
| Only transformer + LLM right | 134 | 13.7% |
| All three wrong | 106 | 10.8% |
| Only LLM right | 76 | 7.8% |
| Only classical + LLM right | 41 | 4.2% |
| Only transformer right | 26 | 2.7% |
| Only transformer + classical right | 10 | 1.0% |
| Only classical right | 8 | 0.8% |

*Table W.4: Agreement patterns (`results/comparison/who_is_right.csv`).*

The classical model almost never finds an interaction on its own (8 pairs): what it gets right is largely a subset of what the neural models get right. **The 106 interactions that all three methods get wrong are dominated by one confusion: 37 are gold `int` pairs that every method labels `effect`.**
- `int` is the only type where "all wrong" (45%) is more common than "all right" (30%).
- `int` → `effect` is also the most common type swap for each method separately (38–41 pairs).
- Many of these sentences read like effects, for example "*may enhance the neuromuscular blocking action of X such as Y*".

Since three very different methods agree on the "wrong" answer, we read this as **ambiguity in the annotation of `int` versus `effect`**, not as a weakness of any one method.

### W.6 Where the gap between methods comes from

| Test subset | Interactions | Transformer | LLM | Classical |
|---|---|---|---|---|
| all | 979 | 0.790 | 0.743 | 0.671 |
| negation in sentence | 137 | **0.814** | 0.735 | 0.560 |
| long sentence (> 57 tokens) | 90 | **0.881** | 0.615 | 0.490 |
| MedLine abstracts | 95 | **0.708** | 0.667 | 0.432 |
| drugs > 10 tokens apart | 394 | 0.710 | 0.649 | 0.581 |
| ≥ 2 other drugs in sentence | 597 | 0.741 | 0.696 | 0.615 |
| no other drugs | 178 | 0.862 | **0.873** | 0.797 |

*Table W.5: Test micro F1 on subsets (`results/comparison/subsets_by_method.csv`).*

The gap is **largest exactly where the classical model is weakest**: negation (+25 points for the transformer), long sentences (+39) and MedLine abstracts (+28). Bag-of-words and dependency-path features cannot represent the scope of a negation or long-range context, and a contextual encoder can. The transformer does not degrade on negation or long sentences at all. In short sentences with only the two target drugs, every method does well and the LLM is best.

### W.7 Data efficiency

| Training data | Transformer (same steps at every size) | XGBoost | Linear SVM |
|---|---|---|---|
| 10% | 0.459 ± 0.096 | **0.568** | 0.552 |
| 25% | 0.600 ± 0.068 | **0.621** | **0.621** |
| 50% | **0.696** | 0.660 | 0.649 |
| 100% | **0.782** | 0.671 | 0.665 |

*Table W.6: Learning curves on the shared subsets (mean over 3 subset seeds; `results/transformer_analysis/learning_curve.csv`, `results/classical/learning_curve.csv`, fig 3).*

**The classical models win when labelled data is scarce.** They lead at 10%, and the two are level at 25%. The transformer pulls ahead from 50% upwards and keeps improving, gaining 0.32 F1 from 10% to 100% against 0.10 for XGBoost. The classical curve has flattened by 50%, so more data would not close its gap. The transformer's curve is still rising.

### W.8 Generalization to unseen drugs

| Bucket (target drugs seen in training) | Interactions | Transformer (5-seed mean) | LLM | Classical |
|---|---|---|---|---|
| one drug seen | 552 | 0.811 | 0.736 | 0.724 |
| both drugs seen | 356 | 0.748 | 0.749 | 0.618 |
| neither drug seen | 71 | 0.732 | 0.765 | **0.551** |
| exact pair is a train interaction | 93 | 0.654 | 0.663 | 0.550 |

*Table W.7: F1 by drug coverage (`results/comparison/coverage/`, fig 5). "Exact pair" is a subset of "both drugs seen". "Neither" has only 71 interactions, so its CIs are wide (about ±0.08).*

No method does best on drug pairs it saw in training, which argues against memorization of pairs. **The neural models hold up on drugs never seen in training. The classical model drops to 0.55**, suggesting its word features lean more on drug names. The transformer's own checks point the same way:
- swapping in random drug names changes only 1.5% of its predictions and leaves F1 unchanged;
- on interactions whose label changed since training, it follows the sentence as often as a placeholder model that cannot see names at all.

### W.9 Combining the methods

A majority vote of the three runs reaches **F1 0.803** (P 0.819, R 0.788). Ties go to the transformer, a rule fixed in advance so that nothing is tuned on the test set. That's 1.3 points above the transformer seed it contains, but below the transformer's two best seeds. The methods' different error profiles (Section W.4) add some value when combined, but not much.

### W.10 Summary

| | Classical | Fine-tuned transformer | LLM (1.5B) |
|---|---|---|---|
| Accuracy (micro F1) | 0.671 | **0.782 ± 0.044** | 0.743 fine-tuned; 0.10–0.14 prompted |
| Strength | fast, cheap, interpretable; best with little data | most accurate; robust to negation, long sentences, unseen drugs | highest recall (0.85) |
| Weakness | negation, long sentences, MedLine, unseen drugs | seed instability; GPU needed | false alarms on repeated drug mentions; slowest; prompting alone fails |
| Training cost | seconds to minutes, CPU | ~27 min per seed, GPU | ~2 h, GPU |

- **When accuracy matters and a GPU is available, a fine-tuned biomedical transformer is the best choice.** Report it as a mean over several seeds, because single runs can differ by 10 points.
- **When labelled data or compute is scarce, a classical model is competitive.** It is also fully interpretable.
- **A small LLM is only useful after fine-tuning.** Even then, its false alarms on repeated drug mentions need fixing before it could match the transformer.
- **All methods share one weakness, `int` vs `effect`,** which points to the annotation scheme rather than the models.
