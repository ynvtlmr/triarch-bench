.PHONY: predict manifest test lint type ci bench analyze plots llm-analysis repro freeze-tier-d freeze-tier-e \
	paper readme

predict:
	uv run python -m predictor --write-exclusions

manifest:
	uv run python -m predictor.manifest

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

type:
	uv run ty check

ci: lint type test predict manifest

# M3 one-cell baseline (C16, S_in 512, S_out 128, bf16, trial 1): writes the one-row manifest and
# prints its sbatch line. SUBMIT=1 submits it; that needs the TRIARCH_* env (triarch.env.example).
GPU ?= h200
MODEL ?= qwen3-0.6b
BENCH_MANIFEST = build/bench_$(MODEL)_$(GPU).csv
bench:
	@mkdir -p build
	awk -F, -v m=$(MODEL) -v g=$(GPU) 'NR == 1 || ($$1 == m && $$2 == g && $$3 == "bf16" && \
		$$4 == 16 && $$5 == 512 && $$6 == 128) {print; n++} END {exit n != 2}' \
		data/manifest.csv > $(BENCH_MANIFEST)
	python3 slurm/submit_sessions.py --manifest $(BENCH_MANIFEST) --trial 1 --only-missing \
		$(if $(SUBMIT),--submit)

# M6/M7 analysis: data/raw/*.csv -> data/derived/ (analyze), plus figures in plots/ (plots)
analyze:
	uv run python -m analysis --no-plots

plots:
	uv run python -m analysis

# DESIGN §9 baseline: llm-analysis 0.2.2 out of the box on every sweep cell. It cannot install on
# Python 3.13+, so it runs in a throwaway 3.11 env outside uv.lock and writes the committed cache
# data/llm_analysis/predictions.csv, which make plots and make repro only read.
llm-analysis:
	uv run --no-project --python 3.11 --with llm-analysis==0.2.2 \
		python -m analysis.llm_analysis_baseline

# Tier-D (DESIGN §6): freeze the all-train rung-3 constants and the A6000 predictions in data/tier_d/
# after M6; commit and push both before `slurm/submit_sessions.py --tier-d`. Refuses to overwrite.
freeze-tier-d:
	uv run python -m analysis.tier_d freeze

# Tier-E (amendment A9): freeze the blind-test predictions for four unseen GPUs in data/tier_e/;
# commit and push before `slurm/submit_sessions.py --tier-e`. Refuses to overwrite.
freeze-tier-e:
	uv run python -m analysis.tier_e freeze

# M8 repro gate: regenerate every derived artifact from the committed CSVs; any byte change or
# new untracked output fails.
repro: predict manifest plots
	@out=$$(git status --porcelain -- data/manifest.csv data/derived plots); \
	if [ -n "$$out" ]; then echo "repro FAIL: outputs differ from the commit:"; echo "$$out"; exit 1; fi; \
	echo "repro OK: data/derived and plots are byte-identical to the commit"

# Paper: fill report/paper.md from data/derived, render HTML with pandoc and print it to PDF in
# headless Chrome, so no LaTeX engine is needed. report/paper.docx is the Preprints.org upload.
CHROME ?= google-chrome
# --columns=1000 keeps pipe tables at natural column widths instead of equal-width columns.
PANDOC_REFS = --citeproc --bibliography=report/references.bib --csl=report/ieee.csl --columns=1000
# M8: the claim table between the claims markers in README.md and report/RELEASE_NOTES.md, from
# data/derived. Not part of repro: data commits land without it during the sweep.
readme:
	uv run python -m report.readme README.md report/RELEASE_NOTES.md

paper: readme
	uv run python -m report.fill
	pandoc report/build/paper.md $(PANDOC_REFS) --number-sections --mathml --standalone \
		--embed-resources --css=report/paper.css --resource-path=. -o report/build/paper.html
	$(CHROME) --headless --no-pdf-header-footer --user-data-dir=$(CURDIR)/report/build/chrome \
		--print-to-pdf=report/paper.pdf file://$(CURDIR)/report/build/paper.html
	pandoc report/build/paper.md $(PANDOC_REFS) --number-sections --resource-path=. \
		-o report/paper.docx
