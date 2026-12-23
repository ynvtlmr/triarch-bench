.PHONY: predict manifest test lint type ci analyze plots repro paper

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

# M6/M7 analysis: data/raw/*.csv -> data/derived/ (analyze), plus figures in plots/ (plots)
analyze:
	uv run python -m analysis --no-plots

plots:
	uv run python -m analysis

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
paper:
	uv run python -m report.fill
	pandoc report/build/paper.md $(PANDOC_REFS) --number-sections --mathml --standalone \
		--embed-resources --css=report/paper.css --resource-path=. -o report/build/paper.html
	$(CHROME) --headless --no-pdf-header-footer --user-data-dir=$(CURDIR)/report/build/chrome \
		--print-to-pdf=report/paper.pdf file://$(CURDIR)/report/build/paper.html
	pandoc report/build/paper.md $(PANDOC_REFS) --number-sections --resource-path=. \
		-o report/paper.docx
