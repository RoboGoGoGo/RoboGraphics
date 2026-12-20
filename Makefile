.DEFAULT_GOAL := run
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PORT ?= 8768
ARGS ?=
export PYTHONPATH := $(CURDIR)/python:$(CURDIR)/../robophysics:$(PYTHONPATH)
export LD_LIBRARY_PATH := $(CURDIR)/.build/driver/usr/lib/x86_64-linux-gnu:$(LD_LIBRARY_PATH)
# An optional Blender installation shared with the scenario asset tools.
BLENDER_ROOT := $(CURDIR)/../roboscenario/runs/asset-blender
ifneq ($(wildcard $(BLENDER_ROOT)/blender-4.5.9-linux-x64/blender),)
export ROBOGRAPHICS_BLENDER ?= $(BLENDER_ROOT)/blender-4.5.9-linux-x64/blender
export LD_LIBRARY_PATH := $(BLENDER_ROOT)/libraries/usr/lib/x86_64-linux-gnu:$(LD_LIBRARY_PATH)
endif
.PHONY: run foreground stop setup test
setup:
	@$(PYTHON) -c 'import robographics, PIL, imageio_ffmpeg' 2>/dev/null || (python3 -m venv .venv && .venv/bin/python -m pip install -e '.[studio]')
run: setup
	@"$(PYTHON)" -m robographics studio --background --port "$(PORT)" $(ARGS)
foreground: setup
	@"$(PYTHON)" -m robographics studio --port "$(PORT)" $(ARGS)
stop:
	@"$(PYTHON)" -m robographics studio --stop --port "$(PORT)"
test:
	@$(PYTHON) -m pytest -q tests
