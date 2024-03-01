VENV = venv
PYTHON = $(VENV)/bin/python3
PIP = $(VENV)/bin/pip
.PHONY: movie
ID ?= 0

run: $(VENV)/bin/activate
		$(PYTHON) run_model.py

logreg: $(VENV)/bin/activate
		$(PYTHON) run_model.py --log-reg

$(VENV)/bin/activate: requirements.txt
		python3 -m venv $(VENV)
		$(PIP) install -r requirements.txt

movie:
		convert ./tmp/attention/$(ID)/\ \ \ 0.png -filter box -resize 1600x1000 -background \
	transparent -gravity center -extent 1600x1000 ./tmp/attention/$(ID)/\ \ \ 0.png
		ffmpeg -framerate 1 -pattern_type glob -i './tmp/attention/$(ID)/*.png' \
	-c:v libx264 -pix_fmt yuv420p out_$(ID).mkv

clean:
		rm -rf __pycache__
		rm -rf $(VENV)
