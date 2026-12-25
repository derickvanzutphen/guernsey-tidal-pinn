#!/usr/bin/env bash
# The overnight experiment in one command:
#
#     ./run_night.sh 14:30          # 14:30 = when you need the laptop back
#
# Before: close the web browser (the laptop has 7 GB of memory), plug in the
# charger, keep the lid open. It keeps the laptop awake by itself.
#   Watch:   tail -f outputs/night3/night.log      (Ctrl+C stops watching, not the run)
#   Stop:    pkill -f night_run.py
#   Result:  outputs/night3/REPORT.md
# Running it again later resumes: finished runs are never repeated.
# Test first (about 20-30 min of tiny runs):   ./venv/bin/python tools/night_run.py --quick
set -euo pipefail
cd "$(dirname "$0")"
DEADLINE=${1:?usage: ./run_night.sh HH:MM   (when you need the laptop back)}
PY=./venv/bin/python
[ -x "$PY" ] || PY=python3
if pgrep -f "tools/night_run.py" > /dev/null; then
  echo "A night run is already going. Watch it with: tail -f outputs/night3/night.log"
  exit 1
fi
mkdir -p outputs/night3
if command -v systemd-inhibit > /dev/null; then
  KEEP_AWAKE=(systemd-inhibit --what=sleep:idle --who=tidepinn --why="night run")
elif command -v caffeinate > /dev/null; then            # macOS
  KEEP_AWAKE=(caffeinate -i)
else
  KEEP_AWAKE=()
  echo "note: cannot stop the computer sleeping automatically; please disable sleep yourself"
fi
nohup "${KEEP_AWAKE[@]}" nice -n 19 "$PY" tools/night_run.py --deadline "$DEADLINE" "${@:2}" \
  > outputs/night3/console.log 2>&1 < /dev/null &
echo "Started. Watch:  tail -f outputs/night3/night.log    Stop:  pkill -f night_run.py"
echo "Nothing new starts after about 30 min before $DEADLINE; the report is in outputs/night3/REPORT.md"
