"""Corrected ten-year CHD outcome (reports/label_audit/outcome_label_audit.md).

The original column TenYearCHD equals TIMECHD <= 3650 and ignores ANYCHD, so it also marks early deaths and
early ends of follow-up as CHD. Here the event field is used as well. The original column is never changed.
"""
import numpy as np
import pandas as pd

TEN_YEARS = 3650
ORIGINAL, CORRECTED, STATUS = "TenYearCHD", "CHD10_corrected", "CHD10_status"
CHD, DIED, ENDED, LATER, NONE = "chd_within_10y", "died_without_chd", "chd_followup_ended_early", "chd_after_10y", "no_chd_at_10y"
FALSE_POSITIVE = (DIED, ENDED)  # the only groups in which the two labels may differ
# Anything that says what happened after the first examination. None of it may be used as a predictor.
AFTER_BASELINE = {ORIGINAL, CORRECTED, STATUS, "DEATH", "ANGINA", "HOSPMI", "MI_FCHD", "ANYCHD", "STROKE", "CVD", "HYPERTEN",
                  "TIMEAP", "TIMEMI", "TIMEMIFC", "TIMECHD", "TIMESTRK", "TIMECVD", "TIMEDTH", "TIMEHYP"}
SOURCE_NAMES = {"male": "SEX", "age": "AGE", "education": "educ", "currentSmoker": "CURSMOKE", "cigsPerDay": "CIGPDAY", "BPMeds": "BPMEDS",
                "prevalentStroke": "PREVSTRK", "prevalentHyp": "PREVHYP", "diabetes": "DIABETES", "totChol": "TOTCHOL", "sysBP": "SYSBP",
                "diaBP": "DIABP", "BMI": "BMI", "heartRate": "HEARTRTE", "glucose": "GLUCOSE"}


def eligible(source):
    """First examination, no CHD before or at it: the outcome is a FIRST event."""
    b = source[(source.PERIOD == 1) & (source.PREVCHD == 0)].reset_index(drop=True)
    if b.RANDID.duplicated().any():
        raise ValueError("a patient appears twice at the first examination")
    if (b.TIMECHD <= 0).any():
        raise ValueError("an eligible patient has CHD on or before day 0")
    return b


def corrected(events):
    """(outcome, status) for eligible patients. Missing or invalid event fields stop the run; nothing is guessed."""
    e = events[["ANYCHD", "TIMECHD", "DEATH", "TIMEDTH"]].astype(float)
    if e.isna().any().any() or not e[["ANYCHD", "DEATH"]].isin([0, 1]).all().all():
        raise ValueError("event fields are missing or invalid; the outcome cannot be constructed")
    chd, early = e.ANYCHD == 1, e.TIMECHD <= TEN_YEARS
    status = np.select([chd & early, chd, early & (e.DEATH == 1) & (e.TIMEDTH == e.TIMECHD), early], [CHD, LATER, DIED, ENDED], NONE)
    return (chd & early).to_numpy(int), status


def censoring_weights(events):
    """Weight of each patient for a ten-year outcome when follow-up may end early (inverse probability of censoring).

    Death without CHD is a competing event: the ten-year status is then KNOWN to be "no CHD", so it is not censoring.
    Only an early end of CHD follow-up in a living patient is censoring. Those patients get weight 0, and the others
    1 / (chance of still being followed just before their event, death or day 3650), by Kaplan-Meier.
    Assumes that ending follow-up early is unrelated to later CHD.
    """
    _, status = corrected(events)
    ended, t = status == ENDED, np.minimum(events.TIMECHD.to_numpy(float), TEN_YEARS + 1)
    before, w = 1.0, np.zeros(len(t))
    for day in np.unique(t):
        here = t == day
        w[here & ~ended] = 1 / before                                # events count before censorings on the same day
        leaving = (here & ended).sum()
        if leaving:
            before *= 1 - leaving / ((t > day).sum() + leaving)
    return w


def check_labels(original, new, status):
    """The two labels may differ only where the audit explained why."""
    original, new, status = (np.asarray(v) for v in (original, new, status))
    if not set(status) <= {CHD, DIED, ENDED, LATER, NONE}:
        raise ValueError(f"unknown {STATUS} values")
    if not np.array_equal(new == 1, status == CHD):
        raise ValueError(f"{CORRECTED} contradicts {STATUS}")
    if not np.array_equal(original == 1, np.isin(status, (CHD, *FALSE_POSITIVE))):
        raise ValueError(f"{ORIGINAL} and {CORRECTED} differ for a reason that was not documented")


def link(ours, baseline):
    """Position in `baseline` of every row of `ours`, matched on all 15 predictors. Must be one-to-one."""
    t = pd.DataFrame({k: baseline[v] for k, v in SOURCE_NAMES.items()}).assign(male=(baseline.SEX == 1).astype(float))
    key = lambda d: [tuple("NA" if pd.isna(v) else round(float(v), 4) for v in r) for r in d[list(SOURCE_NAMES)].to_numpy()]
    theirs, mine = key(t), key(ours)
    place = {k: i for i, k in enumerate(theirs)}
    if len(place) != len(theirs) or len(set(mine)) != len(mine) or set(mine) != set(theirs):
        raise ValueError("patients cannot be matched one-to-one with the event source")
    return np.array([place[k] for k in mine])
