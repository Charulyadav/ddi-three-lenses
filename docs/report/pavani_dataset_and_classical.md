# Report sections: Dataset and Preprocessing; Classical Method and Results

Owner: Pavani (Day 7). Every number below comes from files in this repo; the source file is given in each table caption. Test scores are from the shared `eval/evaluate.py` (micro P/R/F1 over the four interaction types). Section numbers are placeholders, so renumber them to fit the final report.

---

## X. Dataset and Preprocessing

### X.1 The DDI Extraction 2013 corpus

We use the DDI Extraction 2013 corpus (Herrero-Zazo et al., 2013), the benchmark of SemEval-2013 Task 9 (Segura-Bedmar et al., 2013). It contains drug labels from the DrugBank database and research abstracts from MedLine. Every drug mention is annotated with a type (`drug`, `brand`, `group` or `drug_n`). Every pair of mentions in the same sentence is a candidate pair, labelled with one of four interaction types or as negative:

| Label | Meaning | Example cue |
|---|---|---|
| `mechanism` | pharmacokinetic interaction: one drug changes the absorption, metabolism or levels of the other | "X *increases the plasma levels* of Y" |
| `effect` | the combination produces a pharmacodynamic effect | "X *enhances the sedative effect* of Y" |
| `advise` | a recommendation or warning about using the two together | "X *should not be used* with Y" |
| `int` | an interaction is stated, without further detail | "X *interacts with* Y" |
| `negative` | no interaction between this pair | |

We use the official splits: the training set (572 DrugBank and 142 MedLine documents) and the test set of the DDI extraction task (158 DrugBank and 33 MedLine documents). The test set is used only for final evaluation. All tuning happens on the training set.

### X.2 Instance files

All three methods read the same instance files (`data/processed/`). There is one instance per candidate pair, with the official pair ID as a stable key (e.g. `DDI-DrugBank.d519.s3.p0`). We built the instances directly from the official XML rather than from the BigBio version of the corpus, because the XML is split into sentences and lists every candidate pair, negatives included. The BigBio source view keeps only the positive relations, at document level. Our positive counts match BigBio exactly (4,021 train, 979 test).

| Split | Documents with pairs | Sentences with pairs | Pairs | mechanism | effect | advise | int | negative |
|---|---|---|---|---|---|---|---|---|
| Train | 624 | 3,789 | 27,792 | 1,319 | 1,687 | 826 | 189 | 23,771 (85.5%) |
| Test | 191 | 790 | 5,716 | 302 | 360 | 221 | 96 | 4,737 (82.9%) |

*Table X.1: Instance counts (`data/processed/class_counts.json`). One training pair is marked as an interaction but has no type in the XML; it is labelled `int`, as in BigBio, which gives 189 `int` pairs instead of the 188 sometimes reported.*

The data is strongly imbalanced: 85.5% of training pairs are negative, and `int` covers less than 1%. DrugBank provides most pairs (26,005 train, 5,265 test) and MedLine the rest (1,787 and 451).

Each instance stores two versions of its sentence:
- **Original:** the sentence with the real drug names and the character offsets of both target drugs. The transformer's entity markers and the LLM's `<DRUG1>`/`<DRUG2>` tags are built from it.
- **Placeholder:** the two target drugs replaced by `DRUG1` and `DRUG2`, and every other drug mention by `DRUG0`. The classical method uses it, and so does the transformer's placeholder variant.

Placeholders keep the model from relying on drug names and mark how many other drugs a sentence contains. About 0.5% of pairs involve a discontinuous mention (e.g. "*ganglionic or peripheral adrenergic blocking drugs*"). These are replaced at their first span, and a target whose first span overlaps the other target falls back to its next span. We checked that every placeholder sentence contains exactly one `DRUG1` and one `DRUG2`.

We also built shared learning-curve subsets of the training set (`data/splits/`): 10%, 25% and 50% of the pairs, with 3 random seeds each. They are stratified by label and nested within a seed (the 10% subset lies inside the 25% subset). Every method uses them, so the learning curves are directly comparable.

### X.3 Preprocessing for the classical method

The placeholder sentences are lowercased, tokenized, lemmatized and dependency-parsed with scispaCy (`en_core_sci_sm` 0.5.4, spaCy 3.7.5). The three placeholders are registered as single tokens so the parser never splits them. For each pair we store the tokens, the lemmas, the words between the two targets, and the **shortest dependency path** between them, written as lemmas and directed relations (e.g. `drug1 <nsubj decrease >dobj elimination >nmod drug2`). Stopwords are kept on purpose, because words like *not*, *no* and *should* signal negation and advice.

The parser sometimes splits one corpus sentence in two, which leaves no path between the targets. This happens for 98 training pairs (0.4%) and 159 test pairs (2.8%). These pairs are kept with a `no_dep_path` flag. All 159 test pairs of this kind are negative.

---

## Y. Classical Method

### Y.1 Features

Each pair is represented by five feature groups (`methods/classical/features.py`), all fitted on training data only:

| Group | Features | Count (full train) |
|---|---|---|
| `sent_tfidf` | TF-IDF of word unigrams and bigrams over the whole placeholder sentence | 22,173 |
| `between_tfidf` | TF-IDF of unigrams and bigrams over the lemmas between the two drugs | 12,290 |
| `dep_path` | TF-IDF of 1–3-grams over the shortest dependency path | 17,840 |
| `trigger_neg` | counts of trigger words for each interaction type (hand-built lexicons) and of negation cues, in the sentence, between the drugs and on the path | 16 |
| `dist_count` | token distance between the drugs (log value and buckets), sentence length, number of other drugs in the sentence and between the targets, drug order, path length, no-path flag | 14 |

*Table Y.1: Feature groups (52,333 features in total). TF-IDF uses sublinear term frequency and a minimum document frequency of 2. The trigger lexicons were written by hand from the annotation guidelines, not learned from data.*

### Y.2 Models and tuning

We train three classifiers on the same features: multinomial **Logistic Regression**, a one-vs-rest **Linear SVM**, and **XGBoost** (histogram trees, learning rate 0.1, 50% feature subsampling per tree).

Settings are chosen by 5-fold cross-validation on the training set, with folds grouped by document so that no sentence appears on both sides of a split. The TF-IDF vocabularies are refitted inside every fold. The selection metric is the task's micro F1 over the four interaction types. We tune C for the linear models (0.03–100), and the tree depth (4, 8) and number of trees (100–800) for XGBoost. Every model is crossed with four ways of handling class imbalance:
- no handling;
- class weights inversely proportional to class frequency;
- downsampling the negatives to 1 or 2 per positive, in the training folds only.

| Model | No handling | Class weighting | Downsample 1:1 | Downsample 2:1 |
|---|---|---|---|---|
| Logistic Regression | 0.636 | **0.636** (C = 30) | 0.594 | 0.625 |
| Linear SVM | 0.642 | **0.645** (C = 0.3) | 0.600 | 0.632 |
| XGBoost | — | **0.663** (depth 8, 800 trees) | 0.616 | 0.646 |

*Table Y.2: Best 5-fold CV micro F1 per model and imbalance strategy (`results/classical/cv_results.csv`). XGBoost was not run without imbalance handling.*

Class weighting is best for all three models. Downsampling to 1:1 is always worst, since it throws away most negative examples. XGBoost's score levels off at 400–800 trees (0.660 → 0.663), so a larger grid would gain little. Each model is then retrained with its best setting on the full training set and applied once to the test set.

## Z. Classical Results

### Z.1 Test performance

| Model | P | R | **micro F1** | 95% CI | mechanism | effect | advise | int | Train time |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.653 | 0.644 | 0.648 | [0.621, 0.674] | 0.658 | 0.633 | 0.726 | 0.468 | 16 s |
| Linear SVM | 0.682 | 0.650 | 0.665 | [0.639, 0.691] | 0.670 | 0.664 | 0.719 | 0.493 | 7 s |
| **XGBoost** | 0.692 | 0.651 | **0.671** | [0.642, 0.696] | 0.689 | 0.660 | 0.717 | 0.489 | 6.4 min |

*Table Z.1: Test results (`results/master_results.csv`, `results/classical/eval/`). 95% CI: bootstrap over test pairs, 2,000 resamples. Training on 8 CPU cores. Prediction for all 5,716 test pairs takes under 0.3 s (excluding about 28 s of scispaCy parsing).*

The test scores are close to the cross-validation estimates (0.636 / 0.645 / 0.663), so the tuning did not overfit. In paired bootstrap tests:
- **Linear SVM is significantly better than Logistic Regression** (+0.017, p = 0.005).
- **XGBoost and Linear SVM are statistically tied** (+0.005, p = 0.65), although XGBoost trains nearly 60 times slower (6.4 min vs 7 s).
- XGBoost vs Logistic Regression is borderline (p = 0.05) and not significant when whole documents are resampled (p = 0.33).

Resampling documents instead of pairs roughly doubles the width of the intervals, because pairs from the same sentence are correlated.

`int` is the weakest type for every model (F1 below 0.5). Recall is especially low (about 0.37), with 38 of the 96 `int` pairs predicted as `effect`.

| System | Approach | micro F1 |
|---|---|---|
| WBI (SemEval-2013, 2nd) | SVM ensemble | 0.609 |
| FBK-irst (SemEval-2013 winner) | hybrid kernel SVM | 0.651 |
| Kim et al. (2015) | linear SVM, rich features | 0.670 |
| Liu et al. (2016) | CNN | 0.698 |
| PubMedBERT (Gu et al., 2021) | fine-tuned biomedical BERT | 0.824 |
| **Ours: Linear SVM / XGBoost** | TF-IDF + dependency path + triggers | **0.665 / 0.671** |

*Table Z.2: Comparison with published systems on the same test set (`results/classical/day5/published_comparison.csv`; all values checked against the original papers). Some published systems filter candidate pairs with rules before classifying them. We classify every pair.*

Our classical models beat the 2013 challenge winner and match the best published feature-based system. They are about 3 points below the first CNN and about 15 below fine-tuned biomedical transformers.

### Z.2 Feature ablation

| Removed group | XGBoost | Δ | Linear SVM | Δ | Linear SVM CV |
|---|---|---|---|---|---|
| none (all features) | 0.671 | | 0.665 | | 0.645 |
| `sent_tfidf` | 0.636 | **−0.034** | 0.617 | **−0.048** | 0.590 |
| `between_tfidf` | 0.667 | −0.004 | 0.645 | −0.021 | 0.644 |
| `dep_path` | 0.667 | −0.004 | 0.645 | −0.020 | 0.624 |
| `trigger_neg` | 0.680 | +0.009 | 0.667 | +0.002 | 0.641 |
| `dist_count` | 0.693 | +0.023 | 0.664 | −0.002 | 0.650 |

*Table Z.3: Test micro F1 with one feature group removed (`results/classical/ablation.csv`). Settings fixed from tuning. For Linear SVM, cross-validation on train is shown as a check that does not use the test set.*

The **whole-sentence TF-IDF is the most important group** for both models. The words between the drugs and the dependency path each add about 2 points for Linear SVM, but much less for XGBoost. The small hand-built groups do not help, and removing them even raises XGBoost's test score. These are single test-set runs used only for analysis, so differences of about one point may be noise, and we do not change the final model based on them. Note also that removing `dep_path` keeps three path-derived features in other groups (path length, the no-path flag, and triggers on the path), so the ablation slightly understates the value of the path.

XGBoost's own importance scores tell a related story. It draws 39% of its total gain from `sent_tfidf` and 31% from the 16 trigger and negation counts. So the triggers are used heavily, but they are redundant with words the TF-IDF features already carry.

### Z.3 Learning curve

| Training data | Pairs | XGBoost | Linear SVM |
|---|---|---|---|
| 10% | 2,780 | 0.568 ± 0.023 | 0.552 ± 0.004 |
| 25% | 6,948 | 0.621 ± 0.017 | 0.621 ± 0.020 |
| 50% | 13,897 | 0.660 ± 0.014 | 0.649 ± 0.007 |
| 100% | 27,792 | 0.671 | 0.665 |

*Table Z.4: Test micro F1 on the shared subsets (mean ± std over 3 subset seeds; `results/classical/learning_curve.csv`). See also the combined learning-curve figure, `results/figures/fig3_learning_curve.png`.*

The curve rises steeply up to 50% and then flattens: doubling the data from 50% to 100% adds only 1–1.5 points. With 10–25% of the data, the classical models score **higher than the fine-tuned transformer** trained on the same subsets with the same number of steps (0.459 at 10%, 0.600 at 25%). The transformer only pulls ahead from 50% upwards. A cheap feature-based model is therefore a reasonable choice when labelled data is scarce, but more data alone would not close its gap to the transformer.

### Z.4 What the models learn

The highest-weighted Logistic Regression features (`results/classical/day5/figures/top_features_logreg.png`) match the annotation guidelines:
- **mechanism:** pharmacokinetic cues such as *decrease*, *%*, *contain* and the mechanism trigger count;
- **effect:** hedged clinical outcomes such as *drug1 may*, *enhances*, *synergism*, *antagonism*, *rhabdomyolysis*;
- **advise:** recommendation words such as *should*, *advisable*, *dose*;
- **int:** the word *interaction* or *interact* itself, on the dependency path or in the sentence.

The weights also expose two quirks of the dataset:
- The single highest mechanism feature (`drug0 <nsubj delay`) comes from **one** long sentence that lists many drugs and yields 11 mechanism pairs. Because one sentence produces many pairs, a rare phrase can dominate.
- `drug0 :` reflects DrugBank's "Drug: …" formatting, not the interaction itself.

### Z.5 Error analysis

| Test subset | Pairs | Interactions | XGBoost | Linear SVM |
|---|---|---|---|---|
| all | 5,716 | 979 | 0.671 | 0.665 |
| negation in sentence | 1,512 | 137 | 0.560 | 0.520 |
| no negation | 4,204 | 842 | 0.688 | 0.685 |
| ≥ 2 other drugs in sentence | 4,714 | 597 | 0.615 | 0.613 |
| no other drugs | 334 | 178 | 0.797 | 0.795 |
| long sentence (> 57 tokens) | 1,366 | 90 | 0.490 | 0.606 |
| drugs > 10 tokens apart | 2,445 | 394 | 0.581 | 0.551 |
| DrugBank | 5,265 | 884 | 0.695 | 0.683 |
| MedLine | 451 | 95 | 0.432 | 0.492 |

*Table Z.5: Test micro F1 on subsets (`results/classical/day5/error_subsets.csv`).*

**Most errors are detection errors, not type errors.** XGBoost's most frequent mistakes are interactions predicted as negative (effect 104, mechanism 86, advise 45) and negatives predicted as interactions (mechanism 69, effect 64, advise 59). The only large type confusion is `int` → `effect` (38 of 96 `int` pairs), since both are often written as "X enhances / interacts with Y".

Performance drops sharply with:
- negation (0.56 vs 0.69);
- several other drugs in the sentence (0.62 vs 0.80);
- long sentences and distant drug pairs;
- MedLine abstracts (0.43), whose language is less formulaic than DrugBank labels.

243 of the 979 test interactions are missed or mistyped by all three classical models. These are the same contexts where the transformer gains most in the cross-method comparison: on negation, long sentences and MedLine it scores 0.81, 0.88 and 0.71 against XGBoost's 0.56, 0.49 and 0.43 (`results/comparison/`). Bag-of-words and path features cannot represent negation scope or long-range context, and contextual encoders can.

The drug-coverage analysis (`results/comparison/coverage/`) adds one more weakness. On test pairs where neither drug appears in training, XGBoost drops to 0.55, while the neural models stay near their overall scores. This suggests the classical features rely more on drug names.

### Z.6 Limitations

- The trigger lexicons were written by hand.
- The ablation and learning curve are single test-set evaluations, used for analysis and not for model selection.
- Removing `dep_path` keeps three path-derived features, as noted above.
- We classify every candidate pair, with no rule-based filtering of negatives as some published systems do.
- The metric weights all interaction types equally, regardless of clinical severity.

---

### References used in these sections

- Herrero-Zazo et al. 2013. The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions. *J. Biomedical Informatics*. https://doi.org/10.1016/j.jbi.2013.07.011
- Segura-Bedmar, Martínez & Herrero-Zazo 2013. SemEval-2013 Task 9: Extraction of Drug-Drug Interactions from Biomedical Texts. https://aclanthology.org/S13-2056/
- Kim, Liu, Yeganova & Wilbur 2015. Extracting drug–drug interactions from literature using a rich feature-based linear kernel approach. *J. Biomedical Informatics* 55:38–47. https://pmc.ncbi.nlm.nih.gov/articles/PMC4464931
- Liu et al. 2016. Drug-Drug Interaction Extraction via Convolutional Neural Networks. *Comput. Math. Methods Med.* https://pmc.ncbi.nlm.nih.gov/articles/PMC4752975
- Gu et al. 2021. Domain-Specific Language Model Pretraining for Biomedical NLP. *ACM Trans. Comput. Healthcare*. https://arxiv.org/abs/2007.15779
- Berg-Kirkpatrick, Burkett & Klein 2012. An Empirical Investigation of Statistical Significance in NLP. EMNLP. https://aclanthology.org/D12-1091/
