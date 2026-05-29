.PHONY: venv install dataset experiment test clean docker-up docker-down fedavg

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

venv:
	python3 -m venv $(VENV)

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

dataset:
	$(PY) scripts/01_build_dataset.py

experiment:
	$(PY) scripts/02_run_experiment.py

test:
	$(PY) tests/test_gridfedx.py

# 10-node Flower testbed (requires `make dataset` first).
docker-up:
	docker compose -f docker/docker-compose.yml up --build

docker-down:
	docker compose -f docker/docker-compose.yml down -v

# Run the testbed with the FedAvg baseline instead of GridFed-X.
fedavg:
	GRIDFEDX_STRATEGY=fedavg docker compose -f docker/docker-compose.yml up --build

clean:
	rm -rf data/sg_derset/*.npz data/sg_derset/*.json results/*.png results/*.json results/*.txt results/*.md
