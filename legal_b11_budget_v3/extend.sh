#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
flock logs/queue.lock true
if [ -f smoke/0.8B/7/selection.json ] && [ ! -e configs/lock.json ]; then
  exec ./run schedule resume
fi
