.PHONY: run build up down logs test

# One-command startup (foreground, with build).
run:
	./run.sh

# Build the image without starting the container.
build:
	docker compose build

# Start in detached mode (API runs in background).
up:
	mkdir -p docs
	docker compose up -d --build

# Stop and remove containers.
down:
	docker compose down

# Tail container logs.
logs:
	docker compose logs -f

# Run the test suite locally (requires: pip install -e ".[dev]").
test:
	pytest
