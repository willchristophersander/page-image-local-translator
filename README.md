# Page image local translator

A small program the Page image translator extension can talk to. It listens on this computer only, at `127.0.0.1:4317`. The extension sends the words of a line. It does not send the picture.

Japanese is translated with FuguMT. Every other language the extension reads uses NLLB-200 distilled 600M. Both are downloaded the first time you run `python -m app.models`, into a `models/` folder that is not part of this repository.

FuguMT's weights are CC BY-SA 4.0. NLLB-200 is CC-BY-NC-4.0, so those weights are not for commercial use. This repository does not contain the weights.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.models
.venv/bin/uvicorn app.server:app --host 127.0.0.1 --port 4317 --no-access-log
```

Leave that running, then choose Local app in the extension. A connection from another computer is refused.
