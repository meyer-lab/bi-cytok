SHELL := /bin/bash

.PHONY: clean test all figures exploratory testprofile pyright ruff-check-figures ruff-format-figures ruff-check-all ruff-format-all

all: .venv
	source .venv/bin/activate && \
	find figures -name "*.qmd" | while read -r f; do \
		QUARTO_PYTHON=.venv/bin/python quarto render "$$f" --to typst; \
	done

# Manuscript figures (bicytok/figures/figure*.py) into output/; FMT=svg or FMT=pdf
# for vector output, TMP=1 for an exploratory build into output/tmp/
FMT ?= png
figureDir = output$(if $(TMP),/tmp)
figureDeps = $(filter-out $(wildcard bicytok/figures/figure*.py),$(wildcard bicytok/figures/*.py))
figures: $(patsubst bicytok/figures/figure%.py,$(figureDir)/figure%.$(FMT),$(wildcard bicytok/figures/figure*.py))

$(figureDir)/figure%.$(FMT): bicytok/figures/figure%.py $(figureDeps)
	uv run fbuild $* --$(FMT) $(if $(TMP),--tmp)

# Every exploratory analysis (bicytok/figures/exploratory/), always rebuilt
exploratory:
	for f in $$(find bicytok/figures/exploratory -name "*.py" ! -name "__init__.py" | sort); do \
		uv run fbuild $${f#bicytok/figures/} --$(FMT) $(if $(TMP),--tmp) || exit 1; \
	done

clean:
	rm -rf _output

test: .venv
	uv run pytest -s -v -x

.venv: pyproject.toml
	uv sync --dev

testprofile: .venv
	uv run python3 -m cProfile -o profile -m pytest -s -v -x
	gprof2dot -f pstats --node-thres=5.0 profile | dot -Tsvg -o profile.svg

coverage.xml: .venv
	uv run pytest --junitxml=junit.xml --cov=bicytok --cov-report xml:coverage.xml

pyright: .venv
	uv run pyright bicytok

# Ruff linting and formatting for Quarto figures
ruff-check-figures: .venv
	uv run python tools/format_qmd.py check figures

ruff-format-figures: .venv
	uv run python tools/format_qmd.py format figures

# Ruff linting and formatting for all code (including Quarto)
ruff-check-all: .venv
	uv run ruff check --fix bicytok
	uv run ruff check --fix tools
	uv run ruff check --fix figures
	uv run python tools/format_qmd.py check figures

ruff-format-all: .venv
	uv run ruff format bicytok
	uv run ruff format tools
	uv run ruff format figures
	uv run python tools/format_qmd.py format figures
