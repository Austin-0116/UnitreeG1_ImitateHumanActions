#!/usr/bin/env bash
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/IsaacLab_2.3.2"
export PYTHONUNBUFFERED=1 TERM=xterm
exec ./isaaclab.sh -p "$here/show_g1.py" --livestream 2
