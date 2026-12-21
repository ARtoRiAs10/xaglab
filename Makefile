.PHONY: test bench install clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install --break-system-packages -e .

test:
	$(PYTHON) -m pytest tests/ -q

bench:
	$(PYTHON) -m xaglab bench

clean:
	rm -rf build/ dist/ *.egg-info xaglab/*.so xaglab/**/*.so __pycache__ tests/__pycache__
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
