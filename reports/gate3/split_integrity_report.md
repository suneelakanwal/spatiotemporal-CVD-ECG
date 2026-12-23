# Split integrity report

**Result:** all checks pass for all 25 outer folds and their 125 inner folds. The pilot uses seed 101, outer folds 0 and 1 only.

| Check | Result |
|---|---|
| Outer training and test patients are disjoint and cover the cohort | pass, 25 of 25 |
| Each patient is in exactly one test fold per repeat | pass, 5 of 5 repeats |
| Inner folds contain no outer-test patient | pass, 125 of 125 |
| Each outer-training patient is validated exactly once | pass |
| The same seed gives the same split | pass |
| Both classes present in the expected proportion | pass, see below |

Inner folds have 2,713 or 2,714 fitting patients and 678 or 679 validation patients, with 103 to 104 events.

| Seed | Fold | Pilot | Training (events) | Test (events) | Test fold fingerprint |
|---|---|---|---|---|---|
| 101 | 0 | yes | 3,392 (516) | 848 (128) | `ad84e7794c109fba` |
| 101 | 1 | yes | 3,392 (515) | 848 (129) | `4c53ee3d5ceebc80` |
| 101 | 2 |  | 3,392 (515) | 848 (129) | `6ebbaac6b4ef98c8` |
| 101 | 3 |  | 3,392 (515) | 848 (129) | `08d08be4e4fe6111` |
| 101 | 4 |  | 3,392 (515) | 848 (129) | `551502e7c4a8766e` |
| 102 | 0 |  | 3,392 (516) | 848 (128) | `600a8fa65a28a263` |
| 102 | 1 |  | 3,392 (515) | 848 (129) | `99de9cd9408b2530` |
| 102 | 2 |  | 3,392 (515) | 848 (129) | `a84b6f10f255a13a` |
| 102 | 3 |  | 3,392 (515) | 848 (129) | `be4cf7267491acc8` |
| 102 | 4 |  | 3,392 (515) | 848 (129) | `3b8f9636767c5d6b` |
| 103 | 0 |  | 3,392 (516) | 848 (128) | `c6e5757471a06819` |
| 103 | 1 |  | 3,392 (515) | 848 (129) | `3d377ba41ba0f058` |
| 103 | 2 |  | 3,392 (515) | 848 (129) | `9664f32532bd2d8e` |
| 103 | 3 |  | 3,392 (515) | 848 (129) | `cd2440ec85ef0e3a` |
| 103 | 4 |  | 3,392 (515) | 848 (129) | `d056af06fba87b68` |
| 104 | 0 |  | 3,392 (516) | 848 (128) | `fe4c4668c1795b01` |
| 104 | 1 |  | 3,392 (515) | 848 (129) | `91dc68c25bea5913` |
| 104 | 2 |  | 3,392 (515) | 848 (129) | `1fcf53440a4dc086` |
| 104 | 3 |  | 3,392 (515) | 848 (129) | `91bd8abbb9da99eb` |
| 104 | 4 |  | 3,392 (515) | 848 (129) | `f7a0f15830cb6492` |
| 105 | 0 |  | 3,392 (516) | 848 (128) | `1f7b1334363b1ef3` |
| 105 | 1 |  | 3,392 (515) | 848 (129) | `562c50a197b54864` |
| 105 | 2 |  | 3,392 (515) | 848 (129) | `183333e7456f04b2` |
| 105 | 3 |  | 3,392 (515) | 848 (129) | `8e76307d828e1dfc` |
| 105 | 4 |  | 3,392 (515) | 848 (129) | `f0d9bb8f6f841ce9` |

*The fingerprint is a hash of the row numbers in the test fold. It lets a later run prove that it used the same split.*

**A limit of the pilot:** the two pilot test folds do not overlap. Each is part of the *other* fold's training data. Together, the pilot therefore uses all 4,240 patients for fitting or inner validation, though never in the fold where they are test patients. This is why pilot results must not guide the choice of method.
