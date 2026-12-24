# Preprints.org submission package

Everything the Preprints.org submission asks for, filled from `report/paper.md` and the repository
where possible. `[AUTHOR TO CONFIRM]` marks a value only the author can give. `[AT RELEASE]` marks a
value that exists only after the v0.3 release or the final data commit. Nothing here has been
submitted.

Sources, read on 2026-12-23: the Instructions for Authors page, the help-center submission
guidelines, the "submit a preprint" blog post and the official Preprints.org template (Word and
LaTeX, dated 2026-06-24). The live form sits behind an MDPI login, so its exact field order was not
checked; the fields below are the ones those pages and the template name.

## Blocking items before upload

1. **Final data.** The claims block in `README.md` must start with "Final:", and `make paper` must
   run on the final data commit. The abstract's L40S noise-floor slot fills only once the sentinel
   has run on 2 days.
2. **Sections the paper lacks.** Preprints.org requires these, and `report/paper.md` does not have
   them yet. Suggested text for each is in the field table below.
   - Keywords on the first page. The instructions require title, author list, abstract, keywords,
     corresponding-author contact and affiliations on the first page.
   - A "Conflicts of Interest" section placed just before the reference list. The instructions
     require it even when there are none.
   - Funding and Data Availability statements. The template puts both in the back matter, before
     Acknowledgments.
3. **Slots in Section 9, Reproducibility.** Fill "Data commit" with the final data commit hash and
   "Archive DOI" with the Zenodo concept DOI. Remove the "Preprint DOI" slot for version 1.
   Preprints.org prints the DOI on the posted PDF, and the DOI does not exist until posting.
4. **Check the Word file.** Preprints.org builds its own PDF from `report/paper.docx`. Check the
   tables and equations in the docx before upload, as `report/VENUE.md` says.

## Field values

| Field | Value | Status |
|---|---|---|
| Subject area | Computer Science and Mathematics, subcategory Hardware and Architecture. If the form takes a second subject, Artificial Intelligence and Machine Learning. | Recommended. The Hardware and Architecture subject page exists on the site. |
| Article type | Article | Original research with introduction, methods, results and discussion, as the instructions require. |
| Title | Predicting LLM inference throughput on a GPU the model never saw: a pre-registered roofline study on A100, H200 and L40S | From `report/paper.md`. |
| Abstract | See "Abstract" below. | From the paper. The template asks for "a single paragraph of about 200 words maximum"; the paper's abstract is about 194 words. |
| Keywords | LLM inference; GPU benchmarking; roofline model; performance prediction; leave-one-GPU-out validation; pre-registration; energy efficiency; memory bandwidth; vLLM | Drafted from the paper. The template asks for 3 to 10. Must also go on the paper's first page. |
| Author | Yaniv Talmor | From the paper. |
| Affiliation | Independent researcher | The author is an industry partner, capstone project lead and student mentor at Northeastern University (stated by the author); the note to the editors discloses it. |
| Country | Canada | Confirmed by the author. The paper's affiliation line reads "Independent researcher, Vancouver, Canada". |
| Email | ynvtlmr@gmail.com | From the paper. The instructions prefer an institutional email "where possible", or one used on earlier papers. |
| ORCID | [AUTHOR TO CONFIRM] | Encouraged, not required. None is in the repository. `report/VENUE.md` recommends adding one because the screening checks that authors are genuine scholars. |
| Corresponding author | Yaniv Talmor, ynvtlmr@gmail.com | Single author. |
| Author contributions | Optional for a single author. If wanted: "Conceptualization, methodology, software, investigation, formal analysis, writing: Y.T." | The template requires this paragraph only for several authors. |
| Funding | "This research received no external funding." Confirmed by the author; in the paper. | Compute came from Northeastern University's Explorer cluster, which the acknowledgment credits. |
| Conflicts of interest | "The author declares no conflicts of interest." Confirmed by the author; in the paper. | Required section, just before the references. Only the author can declare interests, for example employment by or holdings in a GPU vendor or cloud provider. |
| Data availability statement | See "Data availability statement" below. | Drafted from the repository; the DOI and commit are `[AT RELEASE]`. |
| Use of AI | "The author designed the study. Claude, an AI model by Anthropic, was used to write and review analysis and benchmark code and to draft text, under the author's direction and review." | Confirmed by the author. Already in the paper's Methodology section, subsection "Use of AI tools", which is where the instructions require it. |
| Acknowledgments | "This work was completed in part using the Explorer Cluster, supported by Northeastern University's Research Computing team." | Confirmed by the author; Northeastern Research Computing's requested wording. Already in the paper. |
| Ethics approval and informed consent | Not applicable. The study involves no human or animal subjects. | The template's statements for studies without human or animal subjects. |
| License | CC BY 4.0 | The only license Preprints.org posts under. Submitting grants Preprints.org a perpetual, non-exclusive license to distribute the preprint. |
| Manuscript file | `report/paper.docx`, built by `make paper` | The instructions accept Word or LaTeX. |
| Graphical abstract | Optional. Candidate: `plots/pred_vs_measured.png` | Recommended by the instructions; JPG or PNG, not a screenshot of the abstract. |
| Supplementary files | None. Link the repository and the Zenodo record as external data instead. | Updating a supplementary file later requires a new preprint version. |
| External data links | https://github.com/ynvtlmr/triarch-bench and the Zenodo DOI [AT RELEASE] | The instructions say external data links can be added during submission. |
| Note to the editors | See "Note to the editors" below. | `report/VENUE.md` advises giving the seal release, the repository and an ORCID iD, because the author is independent and uses a Gmail address. |

### Abstract

This is the paper's abstract with its number slots named. `make paper` fills them; copy the
paragraph from `report/build/paper.md` after the final build rather than from here.

> We measure LLM inference throughput, cost and energy for eight open-weight models on three NVIDIA
> accelerators with different memory systems: A100-80GB with HBM2e at 2.04 TB/s, H200 with HBM3e at
> 4.8 TB/s, and L40S with GDDR6 at 0.864 TB/s. All three run one pinned vLLM container under one
> driver. A first-principles roofline predictor sees only datasheet specifications and model
> architecture, and its four global constants are fit on two GPUs and scored on the third. The
> sweep, the held-out split, the folds and the prior predictions were published as a GitHub
> release on 2026-07-07, before the first measurement. On the headline fold, which holds out the
> GDDR6 L40S, the structured predictor's mean absolute percentage error is [LOGO-L40S rung-3 MAPE]
> over [cells] cells, against [rung-1 MAPE] for the uncalibrated roofline and [bandwidth-ratio
> MAPE] for scaling a measured GPU by peak bandwidth. The L40S noise floor from a daily sentinel
> cell is [L40S sentinel CV]. The pre-registered verdict is [verdict]. Under the discard rule in
> force before a post-seal amendment, it is [pre-A6 verdict]. We also report where the L40S wins
> tokens per dollar across a ±20% price band, which GPU wins tokens per joule, and what FP8 buys
> on Hopper and Ada.

### Data availability statement

> The raw measurements, per-try power and clock traces, environment records, the sealed sweep
> manifest, the derived tables and figures, and the code that regenerates them with `make repro`
> are available at https://github.com/ynvtlmr/triarch-bench, release v0.3 (commit [AT RELEASE]),
> and archived on Zenodo at [AT RELEASE: concept DOI]. The pre-registration is release v0.2-seal,
> published 2026-07-07T21:41:03Z; its manifest has SHA-256
> 37b9d8ca537af760ed50de26f5fa9c2bbbb404b64bcfa369b1b7fc4c5a37c356.

### Note to the editors

> I am an industry partner, capstone project lead and student mentor at Northeastern University,
> and I submit this preprint as an independent researcher. The measurements ran on the
> university's Explorer cluster, which the paper acknowledges. This preprint
> reports a pre-registered benchmark: the sweep, held-out split, folds, prior predictions and
> decision thresholds were published as GitHub release v0.2-seal on 2026-07-07, before any
> measurement (https://github.com/ynvtlmr/triarch-bench/releases/tag/v0.2-seal). The full data
> and code are public at https://github.com/ynvtlmr/triarch-bench and archived on Zenodo at
> [AT RELEASE: concept DOI]. My ORCID iD is [AUTHOR TO CONFIRM]. The preprint has not been
> published or posted elsewhere.

## Screening checks

Preprints.org screens every submission, usually within 24 hours on working days. It checks that:

- the content is in English and not previously published;
- the authors are genuine scholars, with real names and emails;
- conflicts of interest are disclosed and AI use is described;
- all figures, references and other components are included;
- strong conclusions come with accessible supporting data.

It discourages posting the same paper on several preprint servers, so do not also post it on
Research Square or TechRxiv. If a journal submission is planned, check that journal's preprint
policy first. The author confirmed it is submitted to Preprints.org only, with no journal submission.

## Steps to submit

1. Wait for the final data commit. `data/derived/cell_status.csv` then has no `missing` rows.
2. In the repository, run the final-data step:
   ```bash
   make ci
   make repro    # data/derived and plots/ match the raw CSVs, byte for byte
   make paper    # runs make readme, then fills and builds report/paper.pdf and report/paper.docx
   ```
   Check that the claims block in `README.md` and `report/RELEASE_NOTES.md` now starts with
   "Final:".
3. Fill the release slot in the paper's Data availability section (keywords, Funding and Conflicts
   of interest are already in `report/paper.md`). Rebuild with `make paper`.
4. Review `report/paper.pdf` and `report/paper.docx`, and the release notes. Fill the
   `[AT RELEASE]` slots in `report/RELEASE_NOTES.md` that are known by now.
5. Commit, push, and switch on the Zenodo GitHub integration for `ynvtlmr/triarch-bench`
   (`report/VENUE.md`, last section). Publish the v0.3 release with the command at the top of
   `report/RELEASE_NOTES.md`. Zenodo then mints a version DOI and a concept DOI.
6. Put the Zenodo concept DOI into the paper's "Archive DOI" slot and this file's data
   availability statement and note, then run `make paper` again.
7. Log in at https://www.preprints.org with an MDPI account (create one if needed) and click
   "Submit" in the top-right corner.
8. Fill the fields from the table above, upload `report/paper.docx`, add the external data links,
   link the ORCID iD, and paste the note to the editors where the form allows comments.
9. Check the declarations the form shows (authorship, license, ethics) and submit.
10. After posting, record the Preprints.org DOI: add `doi:` and `url:` to `preferred-citation` in
    `CITATION.cff`, add the DOI to `.zenodo.json` as a related identifier with relation
    `isSupplementTo`, and fill the "Preprint DOI" slot in `report/RELEASE_NOTES.md`. Updates to a
    posted preprint are limited to about one new version every two weeks to a month.

## Items for the author

- [AUTHOR TO CONFIRM] ORCID iD, in the form, the note to the editors and, if wanted, `CITATION.cff`
  and `.zenodo.json`.
