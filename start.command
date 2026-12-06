#!/bin/bash
# Double-click to start Mosaic Mirror on a Mac: it serves the docs/ folder and opens the page.
# Close this window (or press Ctrl+C) to stop.
cd "$(dirname "$0")/docs" || exit 1
PORT=8123
while lsof -i :$PORT >/dev/null 2>&1; do PORT=$((PORT + 1)); done     # find a free port
(sleep 1; open "http://localhost:$PORT") &
echo "Mosaic Mirror is running at http://localhost:$PORT  (Ctrl+C to stop)"
python3 -m http.server $PORT
