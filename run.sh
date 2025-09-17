#!/usr/bin/env bash
# run.sh (place at beatfitAI/run.sh)
set -e

# source the venv that you created earlier inside backend/.venv
if [ -f "backend/.venv/bin/activate" ]; then
  source backend/.venv/bin/activate
elif [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
else
  echo "Cannot find .venv. Activate manually and rerun."
  exit 1
fi

# start backend (in background)
(cd backend && python app.py) &

# start frontend server
(cd frontend && python -m http.server 8080)
