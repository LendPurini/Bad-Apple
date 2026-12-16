#!/usr/bin/env bash
# Double-click in Finder: opens Terminal, enlarges the window, runs the animation.
cd "$(dirname "$0")" || exit 1
printf '\e[8;46;150t'      # ask Terminal.app for a 150x46 window
./run.sh "$@"
status=$?
echo
read -n 1 -s -r -p "Press any key to close..."
exit $status
