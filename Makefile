# heatmap_tiler_durden: map tiles and their test page, both in Docker.
PORT ?= 8091
BIND ?= 0.0.0.0
# Name shown in the URL: this machine's name, or localhost when the server is bound to loopback only.
HOST ?= $(if $(filter 127.%,$(BIND)),localhost,$(shell hostname -f 2>/dev/null || hostname))
export PORT BIND
STATS_ARGS ?=
RENDER_ARGS ?=
export UID_GID := $(shell id -u):$(shell id -g)

.PHONY: tiles archive up down logs test

# Tiles of the whole world, data/, from the Volight corpus VLT_DIR (see compose.yaml).
# After a change of colours only: make tiles STATS=0
STATS ?= 1
TILES = docker compose --profile tools run --rm --build tiles
tiles:
	mkdir -p data dist
ifneq ($(STATS),0)
	$(TILES) stats --vlt /vlt --out /data $(STATS_ARGS)
endif
	$(TILES) render --out /data $(RENDER_ARGS)

# The same tiles to give away, dist/tiles.tar.gz: the pixels with fewer than MIN_FLIGHTS
# flights are left empty, so that a lone track does not show. Needs `make tiles` first.
MIN_FLIGHTS ?= 3
archive:
	rm -rf dist/tiles
	mkdir -p data dist
	$(TILES) render --out /data --to /dist/tiles --min-flights $(MIN_FLIGHTS) $(RENDER_ARGS)
	cp GIVEN_README.md dist/tiles/README.md
	tar -C dist --owner=0 --group=0 --numeric-owner -czf dist/tiles.tar.gz tiles
	@ls -lh dist/tiles.tar.gz

# Serve the test page on http://<host>:$(PORT) (default 8091), on every interface (BIND).
up:
	mkdir -p data
	docker compose up -d web
	@echo "Tiles: http://$(HOST):$(PORT)/"

down:
	docker compose down

logs:
	docker compose logs -f web

test:
	cargo test --release
