# Where a triarch-bench preprint could go

No preprint, release or Zenodo record is planned (decided 2026-12-23). This note records the venue research.

All facts below come from each venue's official pages, read on 2026-12-23. The author's constraints are no arXiv, no endorsement, no institutional affiliation, and CC BY 4.0 for the paper.

## Recommendation

**Post the paper on Preprints.org.** On 2026-12-23 it was the only server that met every constraint and was taking submissions. It needs no endorsement or affiliation and posts under CC BY 4.0, its only license. Each version gets a Crossref DOI, and Google Scholar indexes it. It has a Computer Science and Mathematics subject, and screening usually takes under 24 hours.

Three things to handle before you submit:

- Preprints.org screens authors with the check "All authors are genuine scholars", and prefers an institutional email. An independent researcher with a Gmail address may get a question. Add an ORCID iD and the GitHub repository to the submission, and put the seal release in the cover note.
- It takes a Word or LaTeX source and posts its own PDF. `make paper` writes `report/paper.docx` for this. Check the docx tables and equations before you upload.
- It requires AI use to be described in the Methods section. The draft has an AI-disclosure slot in the acknowledgments; move it into Section 4 if it applies.

Preprints.org discourages posting the same paper on several servers, so pick one server and stay with it.

**Fallback: Research Square.** Use it if Preprints.org rejects the submission at screening. It gives CC BY 4.0, a Crossref DOI per version and posting in 24 to 48 hours. Its official pages do not state Google Scholar indexing, and a posted preprint cannot be removed.

**Better fit if it reopens: TechRxiv.** IEEE's server fits a performance paper best, and its FAQ lists Crossref and Google Scholar indexing. Submissions were closed on 2026-12-23 for a platform transition, and the newest preprint on the site was dated 2026-03-06. Check it again before you post. If it is open, choose CC BY 4.0, because it also offers CC0.

**Software and data DOI: Zenodo**, through its GitHub integration. The steps are at the end of this note.

## Comparison

| Venue | Endorsement or affiliation | Screening time | DOI | Licenses | Formats | Indexing | Scope fit | Versions | Status on 2026-12-23 |
|---|---|---|---|---|---|---|---|---|---|
| Preprints.org | Neither; author-background check, institutional email preferred | Usually under 24 h | Crossref, new DOI per version | CC BY 4.0 only | Word or LaTeX in, PDF posted | Google Scholar, Crossref, Clarivate Preprint Citation Index, Europe PMC, OpenAlex, Dimensions, Scilit, SHARE | Computer Science and Mathematics subject | New version, new DOI | Open |
| Research Square | Neither; ethics and integrity checks | 24 to 48 h | Crossref, prefix 10.21203, per version | CC BY 4.0 | Not checked | Crossref, Europe PMC; Google Scholar not stated | All fields | Per-version DOIs; posts cannot be removed | Open |
| TechRxiv | Neither; moderator screening | About 4 business days | Yes | CC BY 4.0, CC BY-SA 4.0, CC BY-NC-SA 4.0, CC0 | Any format, 10 MB, PDF recommended | Crossref, Google Scholar, Portico | Electrical engineering and computer science, English only | DOI resolves to the latest version | Closed for platform transition |
| Zenodo | Neither; anyone may deposit | None, published at once | DataCite | Many, including CC BY 4.0 | Any, 50 GB per record | Google Scholar not confirmed: the old FAQ page now returns 404 | Any research output; weak as a paper venue | New version is a new record under one concept DOI | Open |
| SSRN | Neither | Up to 10 business days | Yes, metadata in Crossref | Optional CC BY, CC BY-NC, CC BY-NC-ND, CC0 | Not checked | Not checked | Has a Computer Science Research Network; mostly social science | Authors can remove papers at any time | Open |
| HAL | Affiliation required: "At least one affiliation is mandatory in the deposit" | A few days | HAL identifier; DOI not mentioned | CC BY recommended | Not checked | Not checked | All fields | Deposits cannot be deleted | Excluded by the affiliation rule |
| OSF Preprints, generalist server | Neither | n/a | Crossref | CC0 1.0, CC BY 4.0 | n/a | n/a | All fields | New DOI per version | Submissions suspended since 2025-08-25, "indefinitely" per the 2025-10-16 update |
| engrXiv | Neither | 3 business days | Not checked | CC BY 4.0 default | Not checked | Not checked | Excludes computer science without a strong engineering link | Not checked | Submissions disabled for the holidays |

SSRN's removal rule weakens it for a pre-registered study, since the record of what was claimed should stay fixed. HAL and OSF are out on access, and engrXiv on scope.

## Journal options

- **JOSS, for the software.** Free, Crossref DOI, CC BY 4.0 papers, and it needs an OSI-licensed repository, which MIT is. The repository must have been public for more than 6 months. It went public with the seal on 2026-07-07, so it becomes eligible around 2027-01-08. The JOSS paper describes the software and must not focus on research results, so it complements the preprint without duplicating it. JOSS requires a Zenodo or figshare archive at acceptance and an AI-use disclosure.
- **JSys, for peer review of the paper.** A diamond open-access journal with no fees and a "Systems for ML and ML for systems" area. It takes Solution, Problem, SoK and Tools/benchmark papers, and the Solution and Tools types require an artifact. Submissions are due on Mar 1, May 1, Aug 1 and Oct 1, so the next deadline is 2027-03-01, and reviews return within 1.5 months. Papers are published under **CC BY-NC, not CC BY 4.0**, which conflicts with the stated license preference. JSys forbids simultaneous submission elsewhere, and submissions are public on OpenReview.
- **TMLR.** Rolling submissions with about 9 weeks to a decision, and preprints are allowed. Its FAQ does not state a license. The scope is machine learning rather than systems, so the fit is weaker than JSys.

## Zenodo software DOI from the GitHub release

On 2026-12-23 Zenodo had no record for triarch-bench, and the repository had no webhooks, so the integration has never been enabled.

1. Log in to Zenodo with the GitHub account `ynvtlmr`, open the GitHub settings page, and switch on `ynvtlmr/triarch-bench`.
2. Optionally add a `.zenodo.json` or `CITATION.cff` to the repository to set the creator name, ORCID and the MIT license. Without one, Zenodo takes the metadata from GitHub.
3. Publish a new GitHub release once the measured data are committed, for example `v1.0-data`. Zenodo archives the release tarball and mints two DOIs. The version DOI names that release. The concept DOI always resolves to the latest version, so cite it in the paper's artifact table (Table 12).
4. Zenodo's guide covers releases made after the switch is on, so `v0.2-seal` is not archived automatically. Uploading its tarball to Zenodo by hand would give it a DOI, but a DOI minted now does not attest to a July 2026 date. The seal's evidence stays the GitHub release timestamp, 2026-07-07T21:41:03Z, and the manifest SHA-256 `37b9d8ca537af760ed50de26f5fa9c2bbbb404b64bcfa369b1b7fc4c5a37c356`. The paper says this in Section 5.

## Sources, accessed 2026-12-23

- Preprints.org: <https://www.preprints.org/instructions-for-authors>, <https://www.preprints.org/about>
- Research Square: <https://support.springernature.com/en/support/solutions/articles/6000271860-how-long-will-it-take-for-my-preprint-to-be-posted->, <https://support.springernature.com/en/support/solutions/articles/6000271832-what-does-it-cost-to-submit-my-manuscript-to-research-square->, <https://support.springernature.com/en/support/solutions/articles/6000271868-what-are-research-square-s-editorial-policies->, <https://www.researchsquare.com/request-api>
- TechRxiv: <https://www.techrxiv.org/>, <https://www.techrxiv.org/faqs>
- Zenodo: <https://about.zenodo.org/policies/>, <https://help.zenodo.org/docs/deposit/about-records/>, <https://help.zenodo.org/docs/deposit/manage-versions/>, <https://help.zenodo.org/docs/github/enable-repository/>, <https://zenodo.org/api/vocabularies/licenses/cc-by-4.0>
- SSRN: <https://www.elsevier.support/ssrn/answer/ssrn-review-process>, <https://www.elsevier.support/ssrn/answer/cc-licensing>, <https://www.elsevier.support/ssrn/answer/ssrn-elseviers-preprint-server>
- HAL: <https://static.ccsd.cnrs.fr/en/publishing-workflow/>
- OSF Preprints: <https://www.cos.io/blog/suspension-of-submissions-to-generalist-preprint-server-for-review-and-next-steps-community-servers-hosted-by-osf-preprints-remain-active>, <https://www.cos.io/blog/update-on-future-of-osf-preprints>
- engrXiv: <https://engrxiv.org/about>, <https://engrxiv.org/about/submissions>
- JOSS: <https://joss.readthedocs.io/en/latest/submitting.html>, <https://joss.theoj.org/about>
- JSys: <https://www.jsys.org/cfp>, <https://www.jsys.org/policies>
- TMLR: <https://jmlr.org/tmlr/faq.html>
