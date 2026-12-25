#!/bin/bash
# Run from inside the project folder (the one containing app.py and unet_300.keras)
set -e
python3 -m venv myenv
source myenv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python app.py
