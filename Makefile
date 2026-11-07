.PHONY: install lint format test test-unit test-integration ci clean

install:
	pip install -e ".[dev]"

lint:
	ruff check src/ tests/ scripts/
	ruff format --check src/ tests/ scripts/

format:
	ruff check --fix src/ tests/ scripts/
	ruff format src/ tests/ scripts/

test:
	pytest tests/ -m "not slow" --cov=src/agent_sanitizer --cov-report=term-missing

test-unit:
	pytest tests/unit/ -m "unit"

test-integration:
	pytest tests/integration/ -m "integration"

ci: lint test

clean:
	rm -rf .pytest_cache .ruff_cache .coverage build dist src/*.egg-info
