#!/bin/bash

cd /home/ender/code/EnderLeaf
source .venv/bin/activate
cd ./apps
flet run --web enderleaf_main.py
