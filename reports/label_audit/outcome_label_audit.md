# Outcome-label audit of `TenYearCHD`

**Answers**

| Question | Answer |
|---|---|
| Can the CSV be used as it is? | **No**, not as a ten-year CHD outcome. 265 of its 644 positive labels (41%) are not CHD events |
| Can the labels be corrected? | **Yes**, by linking to the original event fields. All 4,240 patients link one-to-one |
| Can they be corrected from the CSV alone? | **No.** It has no event or date column, so it cannot show which positives are wrong |
| May the dataset be published? | **Not established.** The source says it is unsuitable for publication, but one methods paper was approved individually (section 7) |

No model was trained. The CSV was only read, and its hash was the same before and after. The manuscript was not touched. This folder holds counts only.

**Reproduce:** `scripts/audit_outcome_label.py` (download commands are at the top of the file). All numbers: `counts.json`.

## 1. Sources, and whether they can be trusted

| Source | Role |
|---|---|
| Our CSV, SHA-256 `2c0e57dc…b018` | downloaded by the authors from Kaggle (`aasheesh200/framingham-heart-study-dataset`, version 1); byte-identical to the file there now |
| BioLINCC teaching data, from the CRAN package `riskCommunicator` 1.0.1 | original event fields `ANYCHD` and `TIMECHD` |
| BioLINCC documentation, 2021a | official definitions |

We do not hold a copy received directly from BioLINCC. The CRAN copy was therefore tested:

| Test | Result |
|---|---|
| Counts printed in the official documentation | 21 of 21 equal |
| Example patient records printed there, including event and date | 14 of 14 equal |
| A second public copy (Hugging Face) | identical in all fields and all 11,627 rows |

**Limit:** the second copy may come from the same origin. None of these tests checks `ANYCHD` and `TIMECHD` directly against BioLINCC's own file, though the printed examples cover the related fields `MI_FCHD` and `TIMEMIFC`.

## 2. Who should be included?

**Patients with CHD at baseline must be excluded, and the CSV already does so correctly.**

| Check | Result |
|---|---|
| Patients at the first examination | 4,434 |
| With CHD already present (`PREVCHD = 1`) | 194 |
| Without | 4,240, exactly the patients in the CSV |
| Excluded patients recorded as `ANYCHD = 1` on day 0 | 194 of 194 |
| Included patients with earlier angina or heart attack | 0 |

- **Why exclude them:** the outcome is a *first* CHD event. Their "event" is the disease they already had. Keeping them would add 194 false positives.
- The documentation uses the same rule for new events: first examination and `PREVCHD = 0`.
- Previous stroke is not a reason for exclusion when the outcome is CHD. 25 such patients remain.

## 3. What `TIMECHD` means

According to the documentation, it is the day of the first CHD event **or, if there was none, the day follow-up ended**. The data agree:

| Group | Patients | `TIMECHD` holds |
|---|---|---|
| `ANYCHD = 1` | 1,046 | the event day; never later than a recorded angina or heart attack date |
| `ANYCHD = 0`, died | 824 | the day of death for 821; 3 have conflicting dates |
| `ANYCHD = 0`, alive | 2,370 | the end of all follow-up for 2,338; an earlier end of CHD follow-up for 32 |

**`TIMECHD <= 3650` alone therefore does not mean CHD.** `ANYCHD` is needed as well.

## 4. Comparison

Corrected outcome: `ANYCHD == 1 AND TIMECHD <= 3650`.

| | Positive | Negative |
|---|---|---|
| Existing label | 644 | 3,596 |
| Corrected label | **379** | **3,861** |

**2 × 2 table**

| | Corrected: CHD | Corrected: no CHD | Total |
|---|---|---|---|
| **Existing: positive** | 379 | **265** | 644 |
| **Existing: negative** | **0** | 3,596 | 3,596 |
| **Total** | 379 | 3,861 | 4,240 |

- **Disagreements:** 265 (6.3% of patients). All are in one direction: false positives. No CHD case was missed.
- **Every disagreement** is a patient whose CHD follow-up ended early without CHD.

**What happened to the patients**

| Group | Patients | Existing label |
|---|---|---|
| Genuine CHD within ten years | 379 | 1 |
| Died within ten years without CHD (39 also had a stroke) | 249 | 1, wrong |
| CHD follow-up ended within ten years, no CHD recorded | 16 | 1, wrong or unknown |
| CHD after ten years | 667 | 0 |
| No CHD, followed for CHD beyond ten years | 2,929 | 0 |

- **Deaths without CHD:** 251 within ten years. This is the 249 above plus 2 patients labelled 0, whose source dates conflict (CHD follow-up ends after death). Over the whole 24 years there were 824.
- **The 16:** all are known to have been *alive* at ten years. Only their CHD follow-up stopped early, between days 754 and 3,647. Whether they developed CHD afterwards is **unknown**. An earlier report called them "lost to follow-up", which was imprecise.

**Ten-year CHD rate**

| Method | Rate |
|---|---|
| Existing label | 15.2% |
| Corrected, the 16 counted as no CHD | 8.94% |
| Corrected, the 16 excluded | 8.97% |
| Cumulative incidence, death as a competing event | 8.95% |

The corrected rate hardly depends on how the 16 are handled.

**The exact limit does not matter.** 3,650, 3,652 and 3,653 days all give 379 events. No patient has a `TIMECHD` between 3,647 and 3,655.

## 5. How the existing column was made

133 simple rules were tested: each of 7 event types and every combination of up to three, "within ten years" and "ever", and each date field with its event ignored.

| Rule | Patients who disagree |
|---|---|
| **`TIMECHD <= 3650`, `ANYCHD` ignored** | **0** |
| CHD or death from any cause within ten years | 18 |
| Next different rule (angina, heart attack or fatal CHD, or death) | 64 |
| **`ANYCHD == 1 AND TIMECHD <= 3650`** (the correct one) | 265 |

Only one rule reproduces the column for all 4,240 patients.

Two other public versions, in the R packages `R4HCR` (4,240 patients) and `LSTbook` (4,238), have the **same labels**. The error is therefore in the widely shared file, not in our copy.

## 6. Verified findings and hypotheses

**Verified**
- The CSV's patients and predictors are those of the teaching data.
- The existing labels equal `TIMECHD <= 3650` for every patient.
- 265 positives have no CHD event recorded during the entire follow-up.
- The labels can be corrected by a one-to-one link.

**Hypotheses, not proven**
- *The author of the column forgot the event field.* The match fits a mistake, but we have no statement from whoever made it.
- *The mistake was made before the Kaggle upload of 2022.* Suggested by the other versions; their history was not traced.
- *The event fields equal BioLINCC's own file.* Strongly supported (section 1), not confirmed directly.
- *The 16 had no CHD by ten years.* Unknown.

**Assumptions**
- Ten years = 3,650 days (no effect here).
- Deaths without CHD count as "no CHD". This is right for the question "will this patient develop CHD within ten years?". A competing-event analysis should accompany it.
- The teaching data were altered to protect confidentiality. Corrected labels are therefore right *relative to that dataset*, not necessarily for the real participants.

## 7. Publication and licence (a separate question)

**The matching values prove where the data came from. They give no permission.** This section reports what the sources say; it is not legal advice.

| Evidence | What it says |
|---|---|
| BioLINCC documentation | "this dataset is inappropriate for publication purposes" |
| BioLINCC teaching page | "completely unsuitable for publication purposes since specific statistical measures were used to create anonymous versions" |
| Kaggle page | licence "Unknown"; no source named |
| Other Kaggle copies marked CC0 | set by the uploaders; no evidence that they had the right to do so |
| **`riskCommunicator` paper, PLOS ONE 2022** | used this teaching data and the same 4,240 patients to demonstrate a method. Its use was "**approved on 11 March 2019 (request #7161)**" by NIH/NHLBI, and the paper states that the data were altered |

**What the precedent shows:** NHLBI has approved one published methods demonstration. **What it does not show:** that we have approval. That approval was given to those authors, for that purpose.

**Position:** publication is neither cleared nor ruled out. Written approval from NHLBI/BioLINCC is needed.

## 8. Can we keep this dataset?

**Scientifically: yes, under conditions.**

| Condition | Why |
|---|---|
| Use the corrected outcome, and rerun every Framingham analysis | results from the existing label do not describe CHD |
| Present it as a methods demonstration, not as clinical evidence | the data were altered |
| State the alteration and the label correction openly | readers know the Kaggle file |
| Accept lower precision: 379 events instead of 644, about 76 per test fold | wider intervals; small differences are harder to detect |

**Legally: only with written approval.**

If the existing label were kept, the outcome would have to be renamed "CHD, death, or end of CHD follow-up within ten years". That is not a meaningful clinical outcome, so this is not recommended.

## 9. Proposed next steps, none started

1. Send the revised enquiry (`../pre_final/enquiry_to_biolincc.md`).
2. If approved: create the corrected outcome as a **separate private file**, leaving the CSV unchanged.
3. Revise the protocol for the new outcome, then repeat the audits and the pilot.
4. Only then change the manuscript.

## Sources

- [BioLINCC teaching data documentation](https://biolincc.nhlbi.nih.gov/media/teachingstudies/FHS_Teaching_Longitudinal_Data_Documentation_2021a.pdf)
- [BioLINCC teaching datasets](https://biolincc.nhlbi.nih.gov/teaching/)
- [riskCommunicator paper, PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0265368)
- [riskCommunicator on CRAN](https://cran.r-project.org/web/packages/riskCommunicator/index.html)
- [Second copy of the teaching data](https://huggingface.co/datasets/PriscilaRubim/Framingham)
- [Kaggle dataset used by the authors](https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset)

Read on 23 December 2026.
