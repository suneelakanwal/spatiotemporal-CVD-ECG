# Are the corrected labels attached to the right patients?

**Yes. All 4,240 rows link to exactly one participant, by two independent methods that agree on every row.** No total or percentage is used as proof.

Code: `scripts/verify_row_linkage.py`. Results: `linkage.json`.

## 1. Where the fields come from

| File | Role | SHA-256 |
|---|---|---|
| The authors' CSV, from Kaggle | patients, predictors, original label. **It has no event or date fields** | `2c0e57dc…b018` |
| `framingham.rda` in the CRAN package `riskCommunicator` 1.0.1 | `ANYCHD`, `TIMECHD`, `DEATH`, `TIMEDTH`. This is the BioLINCC Framingham teaching data: 11,627 examinations of 4,434 participants | `8fdd578a…0f56` |
| A second public copy (Hugging Face) | repeat of every check | `d97ba4be…3ae2` |

## 2. Procedure

1. Keep the first examination and participants without CHD: 4,434 − 194 = 4,240.
2. **Link by values:** all 15 predictors must be identical. A missing value must be missing in both files.
3. **Link by position:** CSV row 1 with the first participant in order of study number, row 2 with the second, and so on. No predictor is used.
4. Require both methods to name the same participant.
5. Compare the original label with the linked participant's `TIMECHD`. Neither method used the label.
6. Read `ANYCHD` and `TIMECHD` of the linked participant and compare with the corrected label.

## 3. Result, row by row

| Check | Rows |
|---|---|
| Matched to exactly one participant | **4,240** |
| Unmatched | 0 |
| Ambiguous (several participants fit) | 0 |
| Duplicate records, either file | 0 |
| Participants used twice, or left without a row | 0 |
| Value and position methods name the same participant | **4,240** |
| Original label equals `TIMECHD <= 3650` of the linked participant | **4,240** |
| Corrected label equals `ANYCHD == 1 AND TIMECHD <= 3650` of the linked participant | **4,240** |
| Excluded participants (earlier CHD) found in the CSV | 0 |
| The second copy gives the same link for every row | yes |

**Could a row fit the wrong person by accident?**
- The most similar *wrong* participant differs in at least **3** of 15 predictors, and in 5 or more for 95% of rows.
- Any single predictor can be left out and all participants remain unique.
- If participants were linked at random, the original label would disagree for about 1,092 rows. The best of 1,000 random links still had 1,032 disagreements. The actual number is 0.

## 4. Checking this without publishing patient data

The script writes a private table with one line per patient: row, study number, both links, event fields and labels. It refuses to save it inside the repository. Only its fingerprint is public:

`7f3bcf2537efafd3c61e9af87ceaad5b351a032b64353a58c2b56c73e0eeed25`

Anyone with the same three files can rerun the command, regenerate the table and compare the fingerprint. A co-author can also check chosen rows by hand in the private table. Tests confirm that the check fails if two patients' labels are swapped, even though every total stays the same.

## 5. What remains unproven

- **The event fields were not compared with a file obtained directly from BioLINCC.** They agree with its printed counts and examples, and with a second public copy, which may share the same origin.
- The original label confirms `TIMECHD` around the ten-year limit. It says nothing about `ANYCHD`, which rests on the source file alone.
- The teaching data were altered to protect confidentiality, so labels are correct for this dataset, not necessarily for the real people.
