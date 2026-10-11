.PHONY: install test lint notebooks figures clean all

install:
	pip install -e ".[dev,notebook]"

test:
	pytest

lint:
	ruff check .

notebooks:
	jupyter nbconvert --execute --to notebook --inplace notebooks/*.ipynb

figures:
	python3 scripts/extract_spectral_cache.py
	python3 scripts/generate_social_figures.py
	python3 scripts/generate_social_animations.py
	python3 scripts/export_social_variants.py

clean:
	rm -rf figures
	find outputs -type f \( -name "*.png" -o -name "*.tif" -o -name "*.tiff" \) -delete
	find notebooks -name "*.ipynb" -exec jupyter nbconvert --clear-output --inplace {} +

all: install test lint
