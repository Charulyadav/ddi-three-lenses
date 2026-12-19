# Report content (all sections, in the required order)

Every number in this report comes from files in this repository (`results/master_results.csv`, `results/comparison/`, `results/classical/`, `results/transformer_analysis/`, `results/llm_logs/`, `results/llm_analysis/`).

---

## Title

**Three Lenses on Drug–Drug Interaction Extraction: Classical Features, Fine-Tuned Biomedical Transformers and Large Language Models on DDI 2013**

## Authors

Pavani Jain (jain.pav@northeastern.edu) · Charul (lnu.char@northeastern.edu) · Tejas Prashant Vanjari (vanjari.t@northeastern.edu)
Northeastern University · CS6120 Natural Language Processing

## Contributions per member

| Member | Contributions |
|---|---|
| **Pavani Jain** | Shared data: instance files built from the official DDI 2013 XML (one instance per drug pair, original and placeholder versions), class statistics, and the shared learning-curve subsets. Classical method: scispaCy preprocessing and dependency paths, five feature groups, Logistic Regression / Linear SVM / XGBoost tuned with grouped cross-validation, class weighting vs downsampling, feature ablation, learning curve, feature-weight analysis, error analysis, comparison with published systems. Cross-method comparison: bootstrap confidence intervals and paired significance tests between methods, agreement analysis, hard-subset analysis, majority-vote ensemble. Team unit test file, project demo, and code reviews (PRs #14, #15). |
| **Charul** | Shared repository, predictions file format and master results table. Transformer method: entity-marker and placeholder inputs, pair classifier with weighted loss, document-level validation split, tuning of BioClinical ModernBERT, the 2×2 architecture × domain-pretraining study (BERT, BioBERT, ModernBERT, BioClinical ModernBERT) with 3–5 seeds, markers vs placeholders, matched-step learning curve, epoch-budget check, memorization analysis (name-swap test set, label-changed pairs). Training pipeline on free Kaggle GPUs (fp16 instead of emulated bf16, length-grouped batching, a two-GPU job queue; about 7× faster per epoch). Drug-coverage analysis for all three methods with bootstrap CIs and paired tests. Combined report figures and transformer unit tests (34). |
| **Tejas Prashant Vanjari** | Shared evaluation script (micro P/R/F1 over the four interaction types, per-class F1, macro F1, detection F1, confusion matrix, file-format checks) and the master-table checker, which verifies every number in the master results table against the script. LLM method: drug marking, label definitions, prompts, Pydantic JSON validation, zero-shot and few-shot prompting, LoRA fine-tuning of Qwen2.5-1.5B on a free T4 GPU, validity and inference-time logging, LLM analysis (CIs, paired tests). Cross-method analysis of error kinds (missed interactions, false alarms, wrong types), including the false alarms on repeated drug mentions. Evaluation (33) and LLM (62) unit tests. |
| **All** | Shared rules (test set used only for final evaluation, one evaluation script), cross-method comparison, report writing, code review, presentation. |

---

## Abstract

Drug–drug interactions (DDIs) are a major cause of preventable harm, and most of what is known about them is written in free text. We compare three families of methods for DDI classification on the DDI Extraction 2013 corpus under one controlled protocol: the same official split, the same instance files, and one shared evaluation script. The three families are: (1) feature-based classical machine learning (TF-IDF, dependency paths, trigger words; Logistic Regression, Linear SVM, XGBoost); (2) fine-tuned transformer encoders in a 2×2 design crossing architecture (BERT, ModernBERT) with domain pretraining (general, biomedical); and (3) a small instruction-tuned LLM (Qwen2.5-1.5B), prompted zero- and few-shot and fine-tuned with LoRA.

The fine-tuned biomedical transformer is the most accurate, with BioClinical ModernBERT reaching a micro F1 of **0.782 ± 0.044** over 5 seeds. It is followed by the LoRA-tuned LLM (**0.743**) and classical XGBoost (**0.671**). The prompted LLM fails (0.10–0.14).

Beyond the ranking, we find that:
- the transformer's seed-to-seed spread (0.711–0.818) is larger than the gap to the LLM, so a single run cannot rank the two;
- classical models are better than the transformer when only 10–25% of the training data is available;
- the transformer's advantage is concentrated in negation, long sentences and MedLine abstracts;
- the LLM's main error is false alarms, 41% of them on pairs that repeat the drug names of a real interaction in the same sentence;
- all three methods confuse *int* with *effect* on the same pairs, which points to an ambiguity in the annotation;
- name-swap and drug-coverage tests show little memorization of drug names by the neural models.

---

## 1. Introduction

**Motivation.** Patients often take several drugs at once, and interactions between them can reduce efficacy or cause serious adverse events. Interaction knowledge is spread across drug labels and the biomedical literature. Curating it by hand into resources such as DrugBank is slow and cannot keep pace with new publications. Automatic DDI extraction reads a sentence, takes a pair of drug mentions, and decides whether the sentence states an interaction between them and of what type. It can support pharmacovigilance, interaction-checking systems and knowledge-base curation.

**Problem.** We address the DDI Extraction 2013 classification task (SemEval-2013 Task 9.2). Every pair of drug mentions in a sentence is labelled as one of four interaction types (*mechanism*, *effect*, *advise*, *int*) or as *negative*. Systems are scored by micro F1 over the four interaction types.

**Challenges.**
- **Strong class imbalance:** 85% of candidate pairs are negative, and *int* covers less than 1%.
- **Many pairs per sentence:** sentences often list many drugs, so one sentence produces many correlated candidate pairs, most of them negative.
- **Linguistic difficulty:** negation, hedging and long-range dependencies.
- **Two text genres:** formulaic drug labels (DrugBank) and more varied research abstracts (MedLine).
- **Comparisons are hard to trust:** published systems differ in preprocessing, candidate filtering and evaluation, and modern neural results are usually reported from a single run.
- **Unclear value of LLMs:** it is not clear whether general LLMs help on this task, and at what cost.

**Contributions.**
- **A controlled comparison of three method families** (classical ML, fine-tuned transformers, LLMs) on identical instance files, splits and evaluation code, with all tuning done on training data only.
- **Statistically careful reporting:** bootstrap confidence intervals, paired tests at pair and document level, and multiple seeds. The seed-to-seed variation of fine-tuned transformers is large enough to change the ranking between methods.
- **A 2×2 study separating architecture from domain pretraining.** Domain pretraining helps ModernBERT (+0.073 F1 even with a doubled epoch budget) but not BERT.
- **Evidence on memorization:** name-swap, drug-coverage and label-changed analyses show that the neural models rely on the sentence, not on the drug names.
- **Data efficiency and cost:** the classical model wins with 10–25% of the training data and trains in seconds on a CPU.
- **Cross-method error analysis.** The LLM's gap to the transformer comes mostly from false alarms on repeated drug mentions, and the shared *int*→*effect* errors point to label ambiguity in the corpus.
- **Reproducible materials:** shared data pipeline, evaluation script, 173 unit tests, and a standalone demo.

---

## 2. Prior Work

**The task and corpus.** The DDI corpus (Herrero-Zazo et al., 2013) annotates drug mentions and their interactions in DrugBank documents and MedLine abstracts. It was the benchmark of SemEval-2013 Task 9 (Segura-Bedmar et al., 2013).

**Feature- and kernel-based systems.**
- **The 2013 challenge** was won by FBK-irst (Chowdhury & Lavelli, 2013), a hybrid kernel method with negation and other linguistic features (F1 0.651). It was followed by WBI (Thomas et al., 2013), an ensemble of SVMs (0.609), and UTurku (Björne et al., 2013), built on the TEES system (≈0.59).
- **Kim et al. (2015)** showed that a linear SVM with a rich set of lexical and syntactic features reaches 0.670. That makes it the closest prior work to our classical method.

**Neural models before pretraining.** CNNs over word and position embeddings (Liu et al., 2016; 0.698) and hierarchical RNNs over the sentence and the shortest dependency path (Zhang et al., 2018) improved on feature-based systems. Asada et al. (2018) added the molecular structure of the drugs.

**Pretrained transformers.**
- **BERT** (Devlin et al., 2019) and its biomedical variants changed the state of the art: BioBERT (Lee et al., 2020), the BLUE benchmark (Peng et al., 2019), and PubMedBERT with the BLURB benchmark (Gu et al., 2021). PubMedBERT reaches 0.824 micro F1 on DDI. Gu et al. also showed that pretraining on domain text from scratch helps more than continuing from general text.
- **ModernBERT** (Warner et al., 2024) modernizes the encoder architecture. BioClinical ModernBERT (Sounack et al., 2025) continues its pretraining on biomedical and clinical text.
- **Input design:** entity markers around the target mentions are the standard input for relation classification (Baldini Soares et al., 2019; Zhou & Chen, 2022).
- **Memorization:** Peng et al. (2020) showed that relation-extraction models can rely on entity names rather than context. That motivates our name-swap and coverage tests.

**LLMs in biomedical NLP.**
- Benchmarks of instruction-tuned LLMs find that zero- and few-shot prompting lags well behind fine-tuned models on biomedical relation extraction, while fine-tuning closes much of the gap (Chen et al., 2025; Jahan et al., 2024).
- Parameter-efficient fine-tuning with LoRA (Hu et al., 2022) and QLoRA (Dettmers et al., 2023) makes adapting such models feasible on a single GPU. We use the open Qwen2.5 models (Qwen Team, 2024).

**Evaluation practice.**
- Significance testing in NLP is usually done with paired bootstrap or randomization tests (Berg-Kirkpatrick et al., 2012; Dror et al., 2018).
- Reimers & Gurevych (2017) and Dodge et al. (2020) showed that random seeds alone can change neural results by more than the differences papers report. We follow their advice and report seed distributions.

---

## 3. Methods

### 3.1 Overall design

```mermaid
flowchart TD
    A[Official DDI 2013 XML] --> B[Shared instance files<br/>one row per drug pair<br/>original + DRUG1/DRUG2/DRUG0 sentence]
    B --> C[Classical ML<br/>scispaCy parse → TF-IDF, dependency path,<br/>trigger and distance features<br/>LogReg / Linear SVM / XGBoost]
    B --> D[Fine-tuned transformers<br/>entity markers → encoder → concatenated<br/>marker embeddings → linear head<br/>BERT / BioBERT / ModernBERT / BioClinical ModernBERT]
    B --> E[LLM<br/>prompt with label definitions and DRUG1/DRUG2 tags<br/>Qwen2.5-1.5B: zero-shot, few-shot, LoRA<br/>Pydantic JSON check]
    C --> F[Prediction files, one shared format]
    D --> F
    E --> F
    F --> G[Shared evaluation script<br/>micro P/R/F1 over 4 interaction types, per-class F1]
    G --> H[Cross-method comparison<br/>bootstrap CIs, paired tests, error kinds,<br/>hard subsets, coverage, learning curves, ensemble]
```

*Figure 1: Pipeline. If the template does not render Mermaid, the same figure in plain text:*
`XML → shared instances → {classical | transformer | LLM} → prediction files → shared evaluation → comparison`.

Three shared rules hold throughout:
1. the test set is used only for final scoring;
2. every reported number comes from one evaluation script;
3. all methods read the same instance files.

**Metric.** We report micro precision, recall and F1 over the four interaction types. Pairs where both the gold label and the prediction are *negative* are not counted, and a wrong interaction type counts as one false positive and one false negative. This is the official DDI 2013 measure. We also report per-class F1; macro F1, the unweighted mean of the four per-type F1 scores, so the rare *int* class counts as much as the others; and detection F1, which only asks whether an interaction is found, whatever its type (the other official DDI 2013 score).

### 3.2 Classical machine learning (Pavani)

- **Preprocessing.** Placeholder sentences are lowercased, tokenized, lemmatized and dependency-parsed with scispaCy (Neumann et al., 2019) (`en_core_sci_sm` 0.5.4). Placeholders are kept as single tokens, and stopwords are kept because they carry negation and advice cues.
- **Features** (52,333 in total, fitted on training data only):

  | Group | Features | Count |
  |---|---|---|
  | `sent_tfidf` | TF-IDF unigrams and bigrams over the whole sentence | 22,173 |
  | `between_tfidf` | TF-IDF unigrams and bigrams over the lemmas between the drugs | 12,290 |
  | `dep_path` | TF-IDF 1–3-grams over the shortest dependency path (e.g. `drug1 <nsubj decrease >dobj elimination >nmod drug2`) | 17,840 |
  | `trigger_neg` | counts of hand-built trigger words for each type, and of negation cues, in the sentence, between the drugs and on the path | 16 |
  | `dist_count` | distance between the drugs, sentence length, number of other drugs, drug order, path length | 14 |

- **Models.** Multinomial Logistic Regression, one-vs-rest Linear SVM (scikit-learn; Pedregosa et al., 2011), and XGBoost (Chen & Guestrin, 2016) with histogram trees, learning rate 0.1 and 50% feature subsampling.
- **Tuning.** 5-fold cross-validation on the training set, grouped by document, with TF-IDF refitted inside each fold.
  - Grid: C for the linear models; tree depth and number of trees for XGBoost.
  - Four ways of handling imbalance: none, class weighting, and downsampling negatives to 1:1 or 2:1 (training folds only).
  - Selected settings, all with class weighting: Logistic Regression C = 30, Linear SVM C = 0.3, XGBoost depth 8 with 800 trees.
  - The selected settings were retrained on the full training set.

### 3.3 Fine-tuned transformers (Charul)

- **Input:** the original sentence with the target drugs wrapped in entity markers (`[E1] … [/E1]`, `[E2] … [/E2]`, added to the tokenizer as new tokens). Alternatively, the placeholder sentence, where the model reads the DRUG1 and DRUG2 tokens instead of the start markers.
- **Model:** a pretrained encoder; the hidden states at the two start markers are concatenated and passed to a linear layer over the five labels.
- **Training:** weighted cross-entropy with balanced class weights; AdamW (weight decay 0.01) with linear warm-up over the first 10% of steps and linear decay; early stopping on validation micro F1 (patience 2). Batches group pairs of similar length.
- **Hyperparameters:** tuned on the validation split for the main model, BioClinical ModernBERT, one step at a time (5 runs, seed 1): learning rate 2e-5, 3e-5 and 5e-5 at batch 16; then, at the best learning rate, batch 32 and square-root class weights. Selected: learning rate 5e-5, batch 16, balanced weights, maximum length 512, up to 5 epochs. The same settings were reused for the other models.
- **2×2 design:**
  - architecture {BERT, ModernBERT} × pretraining {general, biomedical};
  - that is: `bert-base-cased`, `dmis-lab/biobert-base-cased-v1.2`, `answerdotai/ModernBERT-base`, `thomas-sounack/BioClinical-ModernBERT-base`;
  - 5 seeds for the main model and 3 for the others;
  - an extra 10-epoch run for ModernBERT-base, which was still improving at epoch 5.
- **Learning curve:** the main model on the shared 10 / 25 / 50% subsets (3 subset seeds), dropping pairs from validation documents. Each subset gets up to the same number of optimizer steps as 5 epochs on the full data (50 / 20 / 10 epochs), with the same early stopping. A fixed 5 epochs left the small subsets undertrained.
- **Memorization tests:**
  - *Name swap:* both target drugs are renamed to random training drugs of the same entity type, and every mention of them in the sentence is renamed too, so the original name cannot leak through a second mention. Labels stay the same. This covers 5,687 of the 5,716 test pairs; the other 29 have discontinuous or overlapping mentions and are kept unchanged. We measure how many predictions change.
  - *Drug coverage:* test pairs are grouped by how many of their two drugs appear in the training data, and by whether the exact pair is a training interaction (Section 3.5).
  - *Label-changed pairs:* for test interactions whose exact pair is a training interaction with a *different* label, we check whether a model predicts the new label or repeats the training one. The placeholder model, which never sees drug names, serves as a control.
- **Hardware:** Kaggle Tesla T4 GPUs with fp16 (bf16 is emulated on T4 and much slower).

### 3.4 LLM (Tejas)

- **Model:** Qwen2.5-1.5B-Instruct, run with greedy decoding.
- **Prompt:** label definitions from the annotation guidelines and the sentence with the two drugs tagged `<DRUG1>`/`<DRUG2>`. The model must answer with JSON `{"label": "<label>"}`.
- **Validation:** every answer is checked with a Pydantic schema. Invalid answers are scored as *negative* and logged.
- **Settings:**
  1. **zero-shot:** label definitions only;
  2. **few-shot:** one fixed training example per label, *negative* included (5 examples), drawn from the training set with a fixed seed;
  3. **LoRA fine-tuning:** rank 16, α = 32, dropout 0.05 on all linear layers (18.5M trainable of 1.54B parameters, 1.2%). Learning rate 2e-4, effective batch 16, one epoch over every interaction in the training documents outside the validation split (3,612) plus one randomly drawn negative per interaction (7,224 examples; that is 16.5% of the 21,866 negatives in those documents). A short prompt that lists the five labels without their definitions, and loss on the answer only. Validation micro F1 on 500 pairs from the validation documents was 0.763. The one-epoch, one-seed budget was set by free-GPU limits.

### 3.5 Statistical analysis and comparison

- **Confidence intervals:** 95% bootstrap confidence intervals with 2,000 resamples over test pairs, plus resampling of whole documents as a more conservative check.
- **Paired tests:** paired bootstrap tests between systems (Berg-Kirkpatrick et al., 2012). For the transformer, every seed is tested separately.
- **Analyses needing one run per method:** agreement, error patterns, subsets and the ensemble. For these we use the transformer's **median seed** (seed 4).
- **Further analyses:** error kinds (missed, false alarm, wrong type), F1 on linguistically hard subsets, drug coverage (whether the target drugs appear in training), learning curves on the shared subsets, and a majority-vote ensemble whose tie-break rule was fixed in advance.

---

## 4. Dataset

**Source.** We use the DDI Extraction 2013 corpus (Herrero-Zazo et al., 2013), with its official split into a training set and the test set of the DDI extraction task. It contains drug labels from DrugBank and research abstracts from MedLine.

The instances are built directly from the official XML (`data/raw/DDICorpus/`) rather than from the BigBio version. The XML is split into sentences and lists every candidate pair, negatives included, while the BigBio source view keeps only the positive relations at document level. Our positive counts match BigBio exactly.

**Instances.** Each instance is one candidate pair of drug mentions in one sentence, with:
- its official pair ID as a stable key (e.g. `DDI-DrugBank.d519.s3.p0`);
- the original sentence and the character offsets of both drugs (used for entity markers and LLM tags);
- a placeholder version, in which the two target drugs become DRUG1 / DRUG2 and every other drug mention becomes DRUG0.

**Labels.**

| Label | Meaning | Example cue |
|---|---|---|
| mechanism | pharmacokinetic interaction (absorption, metabolism, levels) | "X *decreases the clearance* of Y" |
| effect | pharmacodynamic effect of the combination | "X *may reduce the effects* of Y" |
| advise | recommendation or warning | "The combined use of X with Y *is contraindicated*" |
| int | an interaction is stated without detail | "X *may interact with* Y" |
| negative | no interaction between this pair | |

**Statistics.**

| Split | Documents (DrugBank / MedLine) | Sentences with pairs | Pairs | mechanism | effect | advise | int | negative |
|---|---|---|---|---|---|---|---|---|
| Train | 714 (572 / 142) | 3,789 | 27,792 | 1,319 | 1,687 | 826 | 189 | 23,771 (85.5%) |
| Test | 191 (158 / 33) | 790 | 5,716 | 302 | 360 | 221 | 96 | 4,737 (82.9%) |

*Table 1: Corpus statistics (`data/processed/class_counts.json`). Of the 714 training documents, 624 contain at least one candidate pair. One untyped positive pair in the training XML is labelled `int`, as in BigBio, which gives 189 `int` pairs.*

**Data splits.**

| Split | Used by | Content | Pairs |
|---|---|---|---|
| Official train | all methods | all training documents | 27,792 |
| Validation (`data/splits/val_docs.txt`) | transformer, LLM (tuning, early stopping) | 62 training documents (51 DrugBank, 11 MedLine), split by document | 2,314 (409 interactions) |
| Train minus validation | transformer, LLM (fitting) | the remaining training documents | 25,478 |
| 5-fold grouped CV | classical (tuning) | folds by document over the full training set | 27,792 |
| Learning-curve subsets (`data/splits/lc_*`) | all methods | 10 / 25 / 50% of train, stratified by label, nested, 3 seeds | 2,780 / 6,948 / 13,897 |
| Official test | all methods, **final evaluation only** | test documents of the DDI extraction task | 5,716 |

*Table 2: Data splits. No setting was chosen using the test set.*

---

## 5. Results

### 5.1 Main results

| Method | Model | P | R | **micro F1** | mechanism | effect | advise | int | Training | Inference (5,716 pairs) |
|---|---|---|---|---|---|---|---|---|---|---|
| Classical | Logistic Regression | 0.653 | 0.644 | 0.648 [0.621, 0.674] | 0.658 | 0.633 | 0.726 | 0.468 | 16 s, CPU | < 1 s |
| Classical | Linear SVM | 0.682 | 0.650 | 0.665 [0.639, 0.691] | 0.670 | 0.664 | 0.719 | 0.493 | 7 s, CPU | < 1 s |
| Classical | XGBoost | 0.692 | 0.651 | 0.671 [0.642, 0.696] | 0.689 | 0.660 | 0.717 | 0.489 | 6.4 min, CPU | < 1 s |
| Transformer | BioClinical ModernBERT (5 seeds) | 0.792 | 0.772 | **0.782 ± 0.044** | 0.805 | 0.792 | 0.829 | 0.509 | 27 min/seed, T4 | 14 s |
| Transformer | BERT-base (3 seeds) | 0.798 | 0.762 | 0.779 ± 0.013 | 0.790 | 0.781 | 0.856 | 0.522 | 19 min/seed, T4 | 8 s |
| LLM | Qwen2.5-1.5B zero-shot | 0.083 | 0.406 | 0.138 [0.126, 0.151] | 0.230 | 0.309 | 0.035 | 0.016 | none | 68 min, T4 |
| LLM | Qwen2.5-1.5B few-shot | 0.059 | 0.337 | 0.101 [0.091, 0.112] | 0.120 | 0.085 | 0.100 | 0.000 | none | 10 min, L4 |
| LLM | Qwen2.5-1.5B LoRA fine-tuned | 0.662 | **0.847** | 0.743 [0.720, 0.765] | 0.759 | 0.744 | 0.781 | **0.547** | 123 min, T4 | 29 min, T4 |

*Table 3: Test results (`results/master_results.csv`). Square brackets give the 95% bootstrap CI. For the transformers, ± is the standard deviation over seeds. Classical inference excludes about 28 s of scispaCy parsing. All runs used free CPUs or free Colab and Kaggle GPUs. See also `results/figures/fig1_main_results.png`.*

The LLM's output validity was 97.4% (zero-shot), 97.2% (few-shot) and 100% (fine-tuned). Every invalid prompted answer was `"advice"` instead of `"advise"`.

| Method | Model | micro F1 | macro F1 | detection F1 |
|---|---|---|---|---|
| Classical | Logistic Regression | 0.648 | 0.621 | 0.733 |
| Classical | Linear SVM | 0.665 | 0.636 | 0.744 |
| Classical | XGBoost | 0.671 | 0.639 | 0.760 |
| Transformer | BioClinical ModernBERT (5 seeds) | 0.782 | 0.734 ± 0.038 | 0.860 ± 0.048 |
| Transformer | BERT-base (3 seeds) | 0.779 | 0.737 ± 0.011 | 0.868 ± 0.006 |
| LLM | Qwen2.5-1.5B zero-shot | 0.138 | 0.147 | 0.270 |
| LLM | Qwen2.5-1.5B few-shot | 0.101 | 0.076 | 0.280 |
| LLM | Qwen2.5-1.5B LoRA fine-tuned | 0.743 | 0.707 | 0.818 |

*Table 3b: Macro F1 (mean of the four per-type F1 scores) and detection F1 (interaction found, type ignored), from the same evaluation script (`macro_f1` and `detection_f1` in `results/master_results.csv`).*

- **Every trained model finds interactions better than it types them:** detection F1 is about 0.08 above micro F1.
- **The ranking holds under both measures.** BERT-base and BioClinical ModernBERT stay within 0.01 of each other on all three.
- **Macro F1 is below micro F1 for every trained model,** because *int* is the weakest class.
- **The fine-tuned LLM's detection F1 is held back by false alarms:** it finds 93.3% of the interactions (detection recall), but only 72.9% of its detections are real (detection precision).

### 5.2 Significance

| Comparison | F1 difference | Significant (p < 0.05)? |
|---|---|---|
| Transformer vs classical (XGBoost) | +0.041 to +0.148 | yes, for all 5 seeds, also when resampling documents |
| Fine-tuned LLM vs classical | +0.072 | yes (p < 0.001) |
| Transformer vs fine-tuned LLM | −0.032 to +0.075 | 4 seeds better, 1 worse; by document, only 2 of 5 better |
| Linear SVM vs Logistic Regression | +0.017 | yes (p = 0.005) |
| XGBoost vs Linear SVM | +0.005 | no (p = 0.65) |
| Zero-shot vs few-shot LLM | +0.037 | yes (p < 0.001) |

*Table 4: Paired bootstrap tests (`results/comparison/significance.csv`, `results/classical/day5/significance.csv`, `results/llm_analysis/paired_tests.csv`).*

### 5.3 Transformer design study

| | General-domain pretraining | Biomedical pretraining |
|---|---|---|
| BERT | BERT-base 0.779 ± 0.013 | BioBERT 0.776 ± 0.017 |
| ModernBERT | ModernBERT-base 0.637 ± 0.027 (5 epochs); 0.709 ± 0.022 (10 epochs) | BioClinical ModernBERT 0.782 ± 0.044 |

| Input to BioClinical ModernBERT | Seeds | micro F1 |
|---|---|---|
| Entity markers | 5 | 0.782 ± 0.044 |
| Placeholders (no drug names) | 3 | 0.749 ± 0.033 |

*Table 5: 2×2 design and input format (`results/transformer_analysis/`; `results/figures/fig2_two_by_two.png`).*

### 5.4 Classical feature ablation

| Removed group | XGBoost | Δ | Linear SVM | Δ |
|---|---|---|---|---|
| none | 0.671 | | 0.665 | |
| sentence TF-IDF | 0.636 | −0.034 | 0.617 | −0.048 |
| words between drugs | 0.667 | −0.004 | 0.645 | −0.021 |
| dependency path | 0.667 | −0.004 | 0.645 | −0.020 |
| trigger/negation | 0.680 | +0.009 | 0.667 | +0.002 |
| distance/drug count | 0.693 | +0.023 | 0.664 | −0.002 |

*Table 6: Ablation (`results/classical/ablation.csv`). These are single test-set runs used for analysis only; the final model was not changed based on them.*

### 5.5 Data efficiency

| Training data | Classical (XGBoost) | Transformer (same steps at every size) |
|---|---|---|
| 10% | **0.568** | 0.459 ± 0.096 |
| 25% | **0.621** | 0.600 ± 0.068 |
| 50% | 0.660 | **0.696** ± 0.061 |
| 100% | 0.671 | **0.782** ± 0.044 |

*Table 7: Learning curves on the shared subsets (mean over 3 subset seeds; `results/figures/fig3_learning_curve.png`).*

### 5.6 Errors, hard subsets and generalization

| Method | Missed interactions | False alarms | Wrong type |
|---|---|---|---|
| Classical (XGBoost) | 257 | 199 | 85 |
| Transformer (median seed) | 152 | 88 | 79 |
| LLM (fine-tuned) | 66 | 340 | 84 |

| Test subset | Interactions | Transformer | LLM | Classical |
|---|---|---|---|---|
| all | 979 | 0.790 | 0.743 | 0.671 |
| negation in sentence | 137 | 0.814 | 0.735 | 0.560 |
| long sentence (> 57 tokens) | 90 | 0.881 | 0.615 | 0.490 |
| MedLine abstracts | 95 | 0.708 | 0.667 | 0.432 |
| neither target drug seen in training | 71 | 0.732 (5-seed mean) | 0.765 | 0.551 |

| Agreement on the 979 test interactions | Share |
|---|---|
| All three right | 59.0% |
| All three wrong | 10.8% (106 pairs; 37 of them are *int* labelled *effect* by all three) |
| Only the classical model right | 0.8% |

*Table 8: Error kinds (`results/comparison/errors/`), hard subsets (`results/comparison/subsets_by_method.csv`, `coverage/`) and agreement (`who_is_right.csv`). Transformer columns use the median seed unless noted.*

**Memorization tests (transformers).**

| Name swap: model (seeds) | Predictions that change: all pairs | Gold interactions | F1 original → swapped |
|---|---|---|---|
| BERT-base (3) | 2.1% | 6.5% | 0.780 → 0.788 |
| BioBERT (3) | 2.0% | 5.5% | 0.776 → 0.776 |
| ModernBERT-base, 5 epochs (3) | 4.9% | 14.2% | 0.638 → 0.648 |
| BioClinical ModernBERT (2) | 1.5% | 5.2% | 0.804 → 0.803 |

| Label-changed interactions (gold not *int*, n = 24) | Predicts the gold label | Repeats the training label |
|---|---|---|
| Transformer, entity markers (5 seeds) | 0.74 | 0.25 |
| Transformer, placeholders (3 seeds, never sees names) | 0.75 | 0.25 |
| Classical (XGBoost) | 0.46 | 0.38 |
| LLM (fine-tuned) | 0.83 | 0.12 |

*Table 9: Name swap on 5,687 test pairs (`results/transformer_analysis/name_swap.csv`; `results/figures/fig6_name_swap.png`; the main model's name-swap predictions come from seeds 4 and 5) and label-changed pairs (`results/comparison/coverage/label_changed.csv`). Of the 45 interactions whose exact pair had a different label in training, 21 are gold int pairs that were mostly effect in training. Every method, including the placeholder control, repeats the training label on 95 to 100% of them. That is the int/effect confusion, not memorization, so they are left out of this table.*

**Ensemble.** A majority vote of the three methods (ties go to the transformer, a rule fixed in advance) gives a micro F1 of 0.803 (P 0.819, R 0.788).

**Comparison with published systems** (same test set):

| System | Approach | micro F1 |
|---|---|---|
| WBI (2013) | SVM ensemble | 0.609 |
| FBK-irst (2013 winner) | hybrid kernel | 0.651 |
| Kim et al. (2015) | linear SVM, rich features | 0.670 |
| Liu et al. (2016) | CNN | 0.698 |
| PubMedBERT (Gu et al., 2021) | fine-tuned BERT | 0.824 |
| Ours: XGBoost / BioClinical ModernBERT / LoRA LLM | | 0.671 / 0.782 (5-seed mean; best seed 0.818) / 0.743 |

---

## 6. Discussion

**Scientific findings.**
1. **Fine-tuned encoders remain the strongest approach,** but the ranking is fragile. BioClinical ModernBERT has the best mean, yet its seeds span 0.711–0.818. Its worst seed is significantly *below* the fine-tuned LLM and its best is close to PubMedBERT (0.824). One fine-tuning run is not enough to rank neural models on DDI 2013, so we report seed means and per-seed tests.
2. **Domain pretraining is not uniformly helpful.**
   - It adds +0.073 F1 for ModernBERT even after doubling ModernBERT-base's epoch budget (+0.145 at 5 epochs).
   - It adds nothing for BERT (BERT-base 0.779 vs BioBERT 0.776).
   - The newer architecture alone does not help: ModernBERT-base trails BERT-base.
3. **Where context matters, contextual encoders win.**
   - The transformer's advantage over the classical model is largest on negation (+0.25), long sentences (+0.39) and MedLine abstracts (+0.28).
   - Bag-of-words and dependency-path features cannot represent the scope of a negation.
   - In the test sentence *"Combination therapy with Cerezyme (imiglucerase) and ZAVESCA is not indicated"* (gold: advise), both neural models are right and the classical model predicts negative.
4. **Classical models are data-efficient and cheap.** With 10–25% of the training data, XGBoost beats the transformer (0.568 vs 0.459 at 10%). It trains in minutes on a CPU, and its weights are directly interpretable. The top features match the annotation guidelines:
   - *mechanism:* "decrease", "clearance", "%";
   - *effect:* "may", "enhances", "synergism";
   - *advise:* "should", "advisable";
   - *int:* "interaction".

   Its learning curve flattens after 50%, though, so more data alone would not close the gap.
5. **Small LLMs need fine-tuning.**
   - Prompted Qwen2.5-1.5B labels most pairs as interactions (precision 0.06–0.08). One example per label even hurts.
   - LoRA fine-tuning lifts it to 0.743 with the highest recall (0.847) and perfect output validity.
   - Its remaining errors are mostly false alarms. 41% of them occur when a negative pair repeats the drug names of a real interaction in the same sentence. For example, in *"Lithium renal clearance is reduced by thiazides, increasing the risk of lithium toxicity"*, the second mention of lithium is not part of the annotated interaction. The LLM predicts *effect*; the other methods correctly say negative.
   - Without these 390 pairs, the LLM and the transformer (median seed) are nearly tied: 0.793 vs 0.796. This is a sensitivity check, not an official score.
   - A likely reason, not tested: fine-tuning drew one random negative per interaction, so the LLM saw about one in six training negatives: roughly 210 of the 1,281 repeated-mention ones. The transformer and the classical model trained on every negative.
6. **Shared errors point to the annotation.** All three methods label the same *int* pairs as *effect* (37 of the 106 interactions that every method misses). An example is *"Concomitant use of alcohol with phentermine hydrochloride may result in an adverse drug interaction"* (gold: int; all three: effect). Three very different models agreeing suggests the *int*/*effect* boundary in the guidelines is ambiguous. *int* is the weakest class for every model (F1 0.47–0.55).
7. **Little memorization of drug names.**
   - Swapping the drug names changes only 1.5–2.1% of the predictions of BERT-base, BioBERT and BioClinical ModernBERT (4.9% for ModernBERT-base) and leaves F1 unchanged (Table 9).
   - On interactions whose label changed since training, the transformer predicts the new label as often as the placeholder model, which cannot see the names (0.74 vs 0.75).
   - No method does best on drug pairs seen in training.
   - The neural models hold up on drugs never seen in training, while the classical model drops to 0.551.

**Challenges we faced.**
- **Class imbalance:** solved with class weighting, which beat downsampling for every classical model.
- **Overlapping and discontinuous drug mentions:** needed careful placeholder construction.
- **A module-name clash** between the methods' code had to be handled when merging the unit tests.
- **Free GPU limits:** Kaggle and Colab quotas, and slow training on T4s. Switching from emulated bf16 to fp16 and batching pairs of similar length cut an epoch from about 34 to 5 minutes.
- **Undertrained runs:** the small learning-curve subsets, and ModernBERT-base at 5 epochs, were undertrained at first and had to be rerun with matched step budgets.
- **Large seed variance,** which forced multi-seed reporting.

**Strengths.**
- One protocol for all methods: shared instances, splits and evaluation.
- No tuning on the test set.
- Confidence intervals, paired tests and seed distributions.
- A design study, memorization tests and a cross-method error analysis that go beyond a leaderboard.
- Reproducible code with 173 unit tests and a standalone demo.

**Shortcomings.**
- **One dataset.** ChemProt was planned as an optional second dataset but not run.
- **Only a small (1.5B) LLM,** with one fine-tuning seed, one epoch and one negative per interaction (free-GPU limits). Larger models or API models may behave differently.
- **Borrowed hyperparameters:** transformer settings were tuned on one model and reused for the others.
- **Single-run analyses:** the classical ablation and learning curves are single test-set runs used for analysis.
- **A hand-built resource:** the trigger lexicons were written by hand.
- **The metric ignores clinical severity.**

**Future work.**
- Add ChemProt.
- Evaluate larger LLMs, and train them with more (or targeted repeated-mention) negatives.
- Review the *int*/*effect* disagreements by hand.
- Reduce seed variance, for example by averaging seeds or with an ensemble.

---

## References

1. Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., Declerck, T. (2013). The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions. *J. Biomedical Informatics* 46(5). https://doi.org/10.1016/j.jbi.2013.07.011
2. Segura-Bedmar, I., Martínez, P., Herrero-Zazo, M. (2013). SemEval-2013 Task 9: Extraction of Drug-Drug Interactions from Biomedical Texts. *SemEval*. https://aclanthology.org/S13-2056/
3. Chowdhury, M. F. M., Lavelli, A. (2013). FBK-irst: A Multi-Phase Kernel Based Approach for Drug-Drug Interaction Detection and Classification that Exploits Linguistic Information. *SemEval*. https://aclanthology.org/S13-2057/
4. Thomas, P., Neves, M., Rocktäschel, T., Leser, U. (2013). WBI-DDI: Drug-Drug Interaction Extraction using Majority Voting. *SemEval*. https://aclanthology.org/S13-2105/
5. Björne, J., Kaewphan, S., Salakoski, T. (2013). UTurku: Drug Named Entity Recognition and Drug-Drug Interaction Extraction Using SVM Classification and Domain Knowledge. *SemEval*. https://aclanthology.org/S13-2108/
6. Kim, S., Liu, H., Yeganova, L., Wilbur, W. J. (2015). Extracting drug–drug interactions from literature using a rich feature-based linear kernel approach. *J. Biomedical Informatics* 55:38–47. https://pmc.ncbi.nlm.nih.gov/articles/PMC4464931
7. Liu, S., Tang, B., Chen, Q., Wang, X. (2016). Drug-Drug Interaction Extraction via Convolutional Neural Networks. *Comput. Math. Methods Med.* https://pmc.ncbi.nlm.nih.gov/articles/PMC4752975
8. Zhang, Y., et al. (2018). Drug–drug interaction extraction via hierarchical RNNs on sequence and shortest dependency paths. *Bioinformatics* 34(5). https://doi.org/10.1093/bioinformatics/btx659
9. Asada, M., Miwa, M., Sasaki, Y. (2018). Enhancing Drug-Drug Interaction Extraction from Texts by Molecular Structure Information. *ACL*. https://aclanthology.org/P18-2108/
10. Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL*. https://aclanthology.org/N19-1423/
11. Lee, J., et al. (2020). BioBERT: a pre-trained biomedical language representation model for biomedical text mining. *Bioinformatics*. https://doi.org/10.1093/bioinformatics/btz682
12. Peng, Y., Yan, S., Lu, Z. (2019). Transfer Learning in Biomedical Natural Language Processing: An Evaluation of BERT and ELMo on Ten Benchmarking Datasets. *BioNLP*. https://aclanthology.org/W19-5006/
13. Gu, Y., et al. (2021). Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing. *ACM Trans. Comput. Healthcare*. https://arxiv.org/abs/2007.15779
14. Warner, B., et al. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference (ModernBERT). https://arxiv.org/abs/2412.13663
15. Sounack, T., et al. (2025). BioClinical ModernBERT: A State-of-the-Art Long-Context Encoder for Biomedical and Clinical NLP. https://arxiv.org/abs/2506.10896
16. Baldini Soares, L., FitzGerald, N., Ling, J., Kwiatkowski, T. (2019). Matching the Blanks: Distributional Similarity for Relation Learning. *ACL*. https://aclanthology.org/P19-1279/
17. Zhou, W., Chen, M. (2022). An Improved Baseline for Sentence-level Relation Extraction. *AACL*. https://aclanthology.org/2022.aacl-short.21/
18. Peng, H., et al. (2020). Learning from Context or Names? An Empirical Study on Neural Relation Extraction. *EMNLP*. https://aclanthology.org/2020.emnlp-main.298/
19. Chen, Q., et al. (2025). Benchmarking large language models for biomedical natural language processing applications and recommendations. *Nature Communications*. https://doi.org/10.1038/s41467-025-56989-2
20. Jahan, I., Laskar, M. T. R., Peng, C., Huang, J. X. (2024). A comprehensive evaluation of large language models on benchmark biomedical text processing tasks. *Computers in Biology and Medicine* 171:108189. https://doi.org/10.1016/j.compbiomed.2024.108189
21. Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*. https://arxiv.org/abs/2106.09685
22. Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *NeurIPS*. https://arxiv.org/abs/2305.14314
23. Qwen Team (2024). Qwen2.5 Technical Report. https://arxiv.org/abs/2412.15115
24. Neumann, M., King, D., Beltagy, I., Ammar, W. (2019). ScispaCy: Fast and Robust Models for Biomedical Natural Language Processing. *BioNLP*. https://aclanthology.org/W19-5034/
25. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12:2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
26. Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*. https://arxiv.org/abs/1603.02754
27. Berg-Kirkpatrick, T., Burkett, D., Klein, D. (2012). An Empirical Investigation of Statistical Significance in NLP. *EMNLP*. https://aclanthology.org/D12-1091/
28. Dror, R., Baumer, G., Shlomov, S., Reichart, R. (2018). The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. *ACL*. https://aclanthology.org/P18-1128/
29. Reimers, N., Gurevych, I. (2017). Reporting Score Distributions Makes a Difference: Performance Study of LSTM-networks for Sequence Tagging. *EMNLP*. https://aclanthology.org/D17-1035/
30. Dodge, J., et al. (2020). Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping. https://arxiv.org/abs/2002.06305

*All entries were checked against their ACL Anthology, arXiv, journal or DOI page. Double-check full author lists against each paper's own citation when formatting.*

---

## Appendix A: User manual: navigating the submitted material

```
ddi-three-lenses/
├── demo.py                  project demo: live inference with the trained classical models + guided tour
├── tests/test_ddi_project.py   all 173 unit tests of the team in one file
├── data/
│   ├── raw/DDICorpus/       official DDI 2013 XML (input, never edited)
│   ├── build_instances.py   builds the shared instance files
│   ├── processed/           ddi_{train,test}_instances.jsonl, class_counts.json, README
│   ├── make_lc_splits.py    builds the learning-curve subsets
│   ├── splits/              lc_{10,25,50}_seed{1,2,3}.txt, val_docs.txt, README
│   └── analysis/            name-swapped test set
├── eval/                    shared evaluation script (evaluate.py), master-table checker, tests
├── methods/
│   ├── classical/           preprocessing, features, CV tuning, training, Days 4–6 analysis, tests
│   ├── transformer/         training, analysis, figures, Kaggle notebooks, tests
│   └── llm/                 prompting, fine-tuning, analysis, Colab notebook, tests
├── preds/                   one CSV per run: instance_id, gold, pred, method, run_id
├── results/
│   ├── master_results.csv   every reported run with P/R/F1, per-class F1, CI, times
│   ├── classical/           CV results, ablation, learning curve, Day 5 analysis
│   ├── transformer_analysis/   2×2, name swap, coverage, learning curve
│   ├── llm_logs/, llm_analysis/   LLM runs, validity, analysis
│   ├── comparison/          cross-method significance, errors/, coverage/, subsets, ensemble
│   └── figures/             combined report figures (fig1–fig7)
├── tools/build_demo_data.py  refreshes the data embedded in demo.py
└── docs/                    predictions format, report drafts
```

Each method folder has a README with its files and exact commands. Start from `results/comparison/README.md` for the cross-method findings, and `results/master_results.csv` for every number.

## Appendix B: User manual: setting up the environment and running the code

**1. Run the project demo** (no input needed; install the classical requirements from step 2 first)
```
python demo.py
```
Part 1 loads our three trained classical models (Logistic Regression, Linear SVM and XGBoost, in `results/classical/models/`) and runs the full classical pipeline (placeholders, scispaCy parse, features, each model's prediction with its probability or SVM score) on sample sentences built into the file: real test sentences with their gold labels and new sentences. Part 2 is a guided tour of the whole project with the saved predictions of all three methods. Nothing is trained and no GPU is needed. The transformer and LLM are not run live because their weights are not in the repository.

**2. Environment** (Python 3.12; a virtual environment is recommended)
```
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r methods/classical/requirements.txt        # classical method and its parser
pip install -r methods/transformer/requirements.txt      # transformer (GPU needed for training)
pip install -r methods/llm/requirements.txt              # LLM (GPU needed for fine-tuning)
pip install pandas matplotlib "numpy==1.26.4"           # evaluation and figures (keep numpy 1.26 for spaCy)
```
The classical requirements include the scispaCy model `en_core_sci_sm` 0.5.4. The transformer and LLM runs were trained on Kaggle and Colab T4 GPUs. Their notebooks are in `methods/transformer/*.ipynb` and `methods/llm/colab_llm.ipynb`. Scoring, analysis and tests run on a CPU.

**3. Run the tests** (from the repository root)
```
python -m unittest tests/test_ddi_project.py -v          # 173 tests
```

**4. Rebuild the shared data** (optional; the outputs are already committed)
```
python data/build_instances.py
python data/make_lc_splits.py
```

**5. Classical method** (CPU, about 15 minutes in total)
```
python methods/classical/preprocess.py                   # scispaCy parse (~3 min, cached)
python methods/classical/train_cv.py                     # CV tuning on train only
python methods/classical/final_train.py                  # retrain best settings, write preds/classical_*.csv
python methods/classical/day4.py ablation                # feature ablation
python methods/classical/day4.py lc                      # learning curve
python methods/classical/day5.py                         # feature weights, bootstrap, error analysis
```
Run these in order: `day5.py` needs the models saved by `final_train.py`. The scripts stop with a clear message if an earlier step is missing.

**6. Transformer** (GPU; see `methods/transformer/README.md`)
```
python methods/transformer/train.py --model bioclinical-modernbert --seed 1 --lr 5e-5 --batch_size 16 --epochs 5
python methods/transformer/analyze_transformer.py         # CPU
```

**7. LLM** (GPU; the exact commands of the three reported runs; see `methods/llm/README.md`)
```
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id zeroshot-qwen1.5b --epochs 0
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id fewshot-qwen1.5b --epochs 0 --few-shot 1
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id ft-qwen1.5b_seed1 \
    --prompt short --epochs 1 --batch-size 4 --grad-accum 4 --val-limit 500 --neg-ratio 1 --seed 1
python methods/llm/check_outputs.py zeroshot-qwen1.5b fewshot-qwen1.5b ft-qwen1.5b_seed1   # CPU: validity, timing
python methods/llm/analyze_llm.py                        # CPU: CIs, paired tests, per-class, confusion
```
The fine-tuning flags matter: the script's defaults (2 epochs, 2 negatives per interaction, full prompt) would train a different model. `methods/llm/colab_llm.ipynb` and `kaggle_llm.ipynb` run the same commands.

**8. Evaluate and compare** (CPU; `day6_compare.py` uses the scispaCy parse cache from step 5, so run `preprocess.py` first)
```
python eval/evaluate.py preds/                           # micro, per-class, macro and detection F1 for every run
python eval/check_master.py                              # check master_results.csv against the script
python methods/classical/day6_compare.py \
    --runs transformer:bioclinical-modernbert_markers classical:xgboost_weighted llm:ft-qwen1.5b_seed1
python methods/llm/day6_errors.py
python methods/transformer/coverage_comparison.py
python methods/transformer/make_figures.py
```

**9. Refresh the demo after results change**
```
python tools/build_demo_data.py
```

## Appendix C: AI Usage Statement

We used Claude (Anthropic), through the Claude Code assistant, during this project. It helped us write and refactor code (data pipeline, analysis scripts, unit tests and `demo.py`), add code comments, draft and edit report text, and check the report and code for consistency.

The project plan, the three methods and the experimental design were decided by the team. The AI assistant did not produce any data or results: every number in this report comes from running our own code on the official DDI 2013 corpus and scoring it with our shared evaluation script. (Qwen2.5-1.5B, used in Section 3.4, is one of the models we evaluated, not an assistant.)

We reviewed all AI-assisted code and text. Every reported number is checked against the evaluation script by `eval/check_master.py`, the code is covered by 173 unit tests, and every reference was checked against its source page. The team takes full responsibility for the content of this report and the submitted code.
