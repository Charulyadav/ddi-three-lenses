# Example errors (XGBoost, test set)

Random sample (seed 0) per error type, from `errors_xgboost.csv`. DRUG1/DRUG2 are the target pair, DRUG0 are other drugs.

## gold `int` → predicted `effect` (38 errors)

- **MIVACRON** / **lithium**: Other drugs which may enhance the neuromuscular blocking action of DRUG0 such as DRUG1 include certain DRUG0 (e.g., DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , and DRUG0 ), DRUG0 salts, DRUG2 , local DRUG0 , DRUG0 , and DRUG0 .
- **MIVACRON** / **procainamide**: Other drugs which may enhance the neuromuscular blocking action of DRUG0 such as DRUG1 include certain DRUG0 (e.g., DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , and DRUG0 ), DRUG0 salts, DRUG0 , local DRUG0 , DRUG2 , and DRUG0 .
- **nondepolarizing agents** / **tetracyclines**: Other drugs which may enhance the neuromuscular blocking action of DRUG1 such as DRUG0 include certain DRUG0 (e.g., DRUG0 , DRUG2 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , and DRUG0 ), DRUG0 salts, DRUG0 , local DRUG0 , DRUG0 , and DRUG0 .
- **MIVACRON** / **tetracyclines**: Other drugs which may enhance the neuromuscular blocking action of DRUG0 such as DRUG1 include certain DRUG0 (e.g., DRUG0 , DRUG2 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , and DRUG0 ), DRUG0 salts, DRUG0 , local DRUG0 , DRUG0 , and DRUG0 .
- **Barbiturates** / **quinidine**: DRUG1 may decrease the effectiveness of oral DRUG0 , certain DRUG0 , DRUG2 , DRUG0 , DRUG0 , DRUG0 , and DRUG0 .
- **Barbiturates** / **antibiotics**: DRUG1 may decrease the effectiveness of oral DRUG0 , certain DRUG2 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , and DRUG0 .

## gold `mechanism` → predicted `negative` (86 errors)

- **Cholestyramine** / **raloxifene**: DRUG0 : DRUG1 causes a 60% reduction in the absorption and enterohepatic cycling of DRUG2 and should not be coadministered with DRUG0 .
- **fat-soluble vitamins** / **cholestyramine**: Drugs that impair intestinal absorption of DRUG1 , such as DRUG2 , may interfere with the absorption of DRUG0 Capsules.
- **erythromycin** / **terfenadine**: DRUG0 : Clinical drug interaction studies indicate that DRUG1 and DRUG0 can exert an effect on DRUG2 metabolism by a mechanism which may be similar to that of DRUG0 , but to a lesser extent.
- **cephalosporins** / **pramipexole**: Other drugs eliminated via renal secretion: Population pharmacokinetic analysis suggests that coadministration of drugs that are secreted by the cationic transport system (e.g., DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , and DRUG0 ) decreases the oral clearance of DRUG0 by about 20%, while those secreted by the anionic transport system (e.g., DRUG1 , DRUG0 , DRUG0 , DRUG0 , and DRUG0 ) are likely to have little effect on the oral clearance of DRUG2 .
- **Moxifloxacin** / **gelusil**: DRUG1 and DRUG0 reacts faster with DRUG0 and DRUG2 in acidic media whereas with DRUG0 in basic media and DRUG0 in neutral media.
- **Myfortic** / **magnesium**: DRUG0 : Absorption of a single dose of DRUG1 was decreased when administered to 12 stable renal transplant patients also taking DRUG2 - DRUG0 containing DRUG0 (30 mL): the mean Cmax and AUC(0-t) values for MPA were 25% and 37% lower, respectively, than when DRUG0 was administered alone under fasting conditions.

## gold `effect` → predicted `negative` (104 errors)

- **TOBI** / **aminoglycosides**: In clinical studies of DRUG0 , patients taking DRUG1 concomitantly with DRUG0 ( DRUG0 , Genentech), DRUG0 , inhaled DRUG0 , other DRUG0 , or parenteral DRUG2 demonstrated adverse experience profiles similar to the study population as a whole.
- **anticholinergic drugs** / **sympathomimetic agents**: The following agents may increase certain actions or side effects of DRUG1 : DRUG0 , DRUG0 (e.g., DRUG0 ), DRUG0 , DRUG0 (e.g., DRUG0 ), DRUG0 , DRUG0 , DRUG0 (e.g., DRUG0 ), DRUG0 and DRUG0 , DRUG2 , DRUG0 , and other drugs having anticholinergic activity.
- **pantoprazole** / **warfarin**: There have been postmarketing reports of increased INR and prothrombin time in patients receiving DRUG0 , including DRUG1 , and DRUG2 concomitantly.
- **Imexon** / **dacarbazine**: DRUG1 and DRUG2 show additive effects in vitro but not in vivo in human A375 melanoma cells.
- **anticholinergic drugs** / **MAO inhibitors**: The following agents may increase certain actions or side effects of DRUG1 : DRUG0 , DRUG0 (e.g., DRUG0 ), DRUG0 , DRUG0 (e.g., DRUG0 ), DRUG0 , DRUG2 , DRUG0 (e.g., DRUG0 ), DRUG0 and DRUG0 , DRUG0 , DRUG0 , and other drugs having anticholinergic activity.
- **Warfarin** / **fluoxetine**: DRUG1 users had an increased odds ratio of gastrointestinal bleeding upon initiation of DRUG0 (OR = 1.73 [95% CI, 1.25-2.38]), DRUG2 (OR = 1.63 [95% CI, 1.11-2.38]), DRUG0 (OR = 1.64 [95% CI, 1.27-2.12]), DRUG0 (OR = 1.47 [95% CI, 1.02-2.11]).

## gold `advise` → predicted `negative` (45 errors)

- **warfarin** / **XENICAL**: Therefore, as DRUG0 absorption may be decreased with DRUG0 , patients on chronic stable doses of DRUG1 who are prescribed DRUG2 should be monitored closely for changes in coagulation parameters.
- **itraconazole** / **DETROL LA**: For patients receiving DRUG0 or other potent CYP3A4 inhibitors such as other DRUG0 (eg, DRUG1 , DRUG0 ) or DRUG0 (eg, DRUG0 , DRUG0 ) or DRUG0 or DRUG0 , the recommended dose of DRUG2 is 2 mg daily.
- **clarithromycin** / **DETROL LA**: For patients receiving DRUG0 or other potent CYP3A4 inhibitors such as other DRUG0 (eg, DRUG0 , DRUG0 ) or DRUG0 (eg, DRUG0 , DRUG1 ) or DRUG0 or DRUG0 , the recommended dose of DRUG2 is 2 mg daily.
- **aspirin** / **methazolamide**: Caution is advised for patients receiving high-dose DRUG1 and DRUG2 concomitantly, as anorexia, tachypnea, lethargy, coma and death have been reported with concomitant use of high-dose DRUG0 and DRUG0 .
- **paricalcitol** / **ritonavir**: A multiple dose drug-drug interaction study demonstrated that DRUG0 approximately doubled DRUG0 AUC0- . Since DRUG0 is partially metabolized by CYP3A and DRUG0 le is known to be a strong inhibitor of cytochrome P450 3A enzyme, care should be taken while dosing DRUG1 with DRUG0 and other strong P450 3A inhibitors including DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG0 , DRUG2 , DRUG0 , DRUG0 or DRUG0 .
- **mazindol** / **phenelzine**: You cannot take DRUG1 if you have taken a DRUG0 ( DRUG0 ) such as DRUG0 ( DRUG0 ), DRUG0 ( DRUG0 ), or DRUG2 ( DRUG0 ) in the last 14 days.

## gold `negative` → predicted `effect` (64 errors)

- **MIVACRON** / **enflurane**: A greater potentiation of the neuromuscular blocking effects of DRUG1 may be expected with higher concentrations of DRUG2 or DRUG0 .
- **acetyl-l-carnitine** / **alpha lipoic acid**: Protective effect of DRUG1 and DRUG2 against the acute toxicity of diepoxybutane to human lymphocytes.
- **Sunitinib** / **docetaxel**: DRUG1 as a single agent exhibits anti-proliferative effects in vitro in NSCLC cell lines with EGFR T790M and K-ras mutations but the sequential administration of DRUG2 followed by DRUG0 is superior to DRUG0 followed by DRUG0 and concurrent administration.
- **Hyaluronan lyase** / **collagenase**: DRUG1 had a limited effect and DRUG2 was ineffective.
- **propoxyphene** / **antidepressants**: Such occurrences have been reported when DRUG1 was administered to patients on DRUG2 , DRUG0 , or DRUG0 -like drugs.
- **tricyclic antidepressants** / **ELDEPRYL**: Severe toxicity has also been reported in patients receiving the combination of DRUG1 and DRUG0 and DRUG0 and DRUG2 .

## gold `negative` → predicted `mechanism` (69 errors)

- **phenytoin** / **phenobarbital**: Since DRUG0 ( DRUG0 ) may interact with concurrently administered DRUG0 , periodic serum level determinations of these drugs may be necessary (eg DRUG0 may increase the plasma concentrations of DRUG1 and DRUG2 ).
- **perindoprilat** / **diuretics**: The bioavailability of DRUG1 was reduced by DRUG2 , however, and this was associated with a decrease in plasma ACE inhibition.
- **gemfibrozil** / **rifampin**: An inhibitor of CYP2C8 (such as DRUG1 ) may increase the AUC of DRUG0 and an inducer of CYP2C8 (such as DRUG2 ) may decrease the AUC of DRUG0 .
- **fat-soluble vitamins** / **Zemplar**: Drugs that impair intestinal absorption of DRUG1 , such as DRUG0 , may interfere with the absorption of DRUG2 Capsules.
- **digoxin** / **Mexitil**: DRUG0 does not alter serum DRUG1 levels but DRUG0 , when used to treat gastrointestinal symptoms due to DRUG2 , has been reported to lower serum DRUG0 levels.
- **Aspirin** / **SKELID**: DRUG1 may decrease bioavailability of DRUG0 by up to 50% when taken 2 hours after DRUG2 .

## gold `effect` → predicted `mechanism` (15 errors)

- **stavudine** / **doxorubicin**: In vitro data indicate that the phosphorylation of DRUG1 is also inhibited at relevant concentrations by DRUG2 and DRUG0 .
- **docetaxel** / **sunitinib**: The molecular basis of this synergism is that the signaling pathways that were initially activated by DRUG1 exposure were efficiently suppressed by the subsequent exposure to DRUG2 .
- **stavudine** / **ribavirin**: In vitro data indicate that the phosphorylation of DRUG1 is also inhibited at relevant concentrations by DRUG0 and DRUG2 .
- **ACE inhibitors** / **lithium**: DRUG0 : Increased serum DRUG0 levels and symptoms of DRUG0 toxicity have been reported in patients receiving DRUG1 during therapy with DRUG2 .
- **Thiazide drugs** / **tubocurarine**: DRUG1 may increase the responsiveness of DRUG2 .
- **cinacalcet** / **darbepoetin**: Reduction of PTH by DRUG1 is associated with a decrease in DRUG2 requirement.
