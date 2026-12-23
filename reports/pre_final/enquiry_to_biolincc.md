# Draft enquiry to BioLINCC

**Not sent.** Send it from an institutional address, through the [contact form](https://biolincc.nhlbi.nih.gov/contact/). Replace the parts in square brackets.

---

**Subject:** Request for approval to publish a methods demonstration using the Framingham teaching dataset

Dear BioLINCC team,

We are preparing a paper on machine-learning methods for ten-year coronary heart disease (CHD) risk. We used a public file from Kaggle (`aasheesh200/framingham-heart-study-dataset`, 4,240 rows), which names no source.

We have found that its participants and 15 baseline variables match the BioLINCC Framingham teaching dataset exactly (PERIOD = 1, PREVCHD = 0). We know that your documentation describes this dataset as inappropriate for publication.

We also know that its use in one published methods paper was approved by NHLBI (request #7161, 11 March 2019; riskCommunicator, PLOS ONE 2022).

Our questions:

1. **Could we receive similar approval** to use the teaching dataset in a peer-reviewed methods paper? We would state that the data were altered for confidentiality, make no clinical claims, and share no participant-level data.
2. If so, should we first request the dataset from you directly, and what acknowledgement or conditions would apply?
3. Please confirm our reading of two fields: for participants with ANYCHD = 0, TIMECHD holds the end of CHD follow-up. The Kaggle outcome equals TIMECHD <= 3650 alone, so it marks 265 participants without a CHD event as positive. We would use ANYCHD = 1 and TIMECHD <= 3650 instead.
4. If approval is not possible, is FHS-Cohort the right collection for this question, and what ethics approval would researchers at [institution, country] need?

We have paused our analysis until we hear from you.

Kind regards,
[Name, position, institution]
