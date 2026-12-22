.PHONY: test bench install clean build

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip --break-system-packages

build:
	$(PYTHON) -m pip --break-system-packages install setuptools wheel 2>/dev/null || true
	$(PYTHON) setup.py build_ext --inplace

install:
	$(PIP) install -e .

test: build
	$(PYTHON) -m pytest tests/ -q

bench: build
	$(PYTHON) -m xaglab bench

clean:
	rm -rf build/ dist/ *.egg-info xaglab/*.so xaglab/**/*.so __pycache__ tests/__pycache__ xaglab/*/__pycache__
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -f *.ckpt.json *.log.json xaglab_lns.log.json xaglab_lns.ckpt.json
