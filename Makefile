.DEFAULT_GOAL := run
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PORT ?= 8768
ARGS ?=
export PYTHONPATH := $(CURDIR)/python:$(CURDIR)/../robophysics:$(PYTHONPATH)
export LD_LIBRARY_PATH := $(CURDIR)/.build/driver/usr/lib/x86_64-linux-gnu:$(LD_LIBRARY_PATH)
.PHONY: run setup test
setup:
	@$(PYTHON) -c 'import robographics, PIL, imageio_ffmpeg' 2>/dev/null || (python3 -m venv .venv && .venv/bin/python -m pip install -e '.[studio]')
run: setup
	@"$(PYTHON)" -m robographics studio --port $(PORT) $(ARGS)
test:
	@$(PYTHON) -m pytest -q tests
