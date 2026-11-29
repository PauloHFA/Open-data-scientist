.PHONY: install test reproduce pilot publish sandbox

install:
	python -m pip install -e ".[test]"

test:
	python -m pytest -q

reproduce:
	dados-agent catalog data/sample/dengue_municipal.csv
	dados-agent investigate data/sample/dengue_municipal.csv --hypothesis dengue_saneamento
	dados-agent investigate data/sample/dengue_municipal.csv --hypothesis dengue_clima
	dados-agent negatives

pilot:
	dados-agent pilot data/sample/dengue_pilot_panel.csv --count 20 --output-dir artifacts/pilot

publish:
	dados-agent publish --output-dir artifacts/pilot --site-dir site

sandbox:
	docker build -t dados-abertos-agent .
	docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,noexec,nosuid,size=64m --memory 1g --cpus 1 --pids-limit 128 -v "$(CURDIR)/artifacts:/output:rw" dados-abertos-agent
