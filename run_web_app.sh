#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f "venv/bin/activate" ]; then
    echo "ERROR: Virtual environment not found at venv/"
    echo "Run: python3 -m venv venv && pip install -r requirements.txt"
    exit 1
fi

source venv/bin/activate
echo "Starting Face Mask Detection Web Application..."
python app.py &
SERVER_PID=$!

# Wait for the server to be ready
echo "Waiting for server..."
for i in $(seq 1 30); do
    if curl -sf http://localhost:5000/health > /dev/null 2>&1; then
        echo "Server is ready!"
        if command -v xdg-open &> /dev/null; then
            xdg-open http://localhost:5000
        elif command -v open &> /dev/null; then
            open http://localhost:5000
        fi
        break
    fi
    sleep 1
done

echo "Press Ctrl+C to stop the server."
wait $SERVER_PID
