#!/bin/bash
# Startup script of a rented machine: cloud.py fills in the @...@ and Vast runs it at every start.
# It lets this rental's own SSH key in, and stops the machine, keeping its disk, when its time is
# up or when nobody has asked after it for half an hour and no job runs. Vast has no such limit.
mkdir -p @HOME@ ~/.ssh && cd @HOME@ || exit 1
chmod 700 ~/.ssh
grep -qsF "@KEY@" ~/.ssh/authorized_keys || echo "@KEY@" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
date +%s > born
touch seen
command -v curl > /dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates; } > /dev/null 2>&1

cat > guard.sh <<'END'
API=https://console.vast.ai/api/v0/instances/$CONTAINER_ID/
# The machine's own key goes in on stdin, so it never shows in a process list or a log.
vast() { curl -sS --max-time 20 -o /dev/null -w '%{http_code}' -H @- "$@" "$API" <<< "Authorization: Bearer $CONTAINER_API_KEY"; }
if [ -n "$CONTAINER_ID" ] && [ -n "$CONTAINER_API_KEY" ]; then
  echo "armed: stops after @SECONDS@ seconds (Vast answers $(vast))"
else
  echo "not armed: this machine has no key of its own"
fi
while sleep 30; do
  now=$(date +%s) why=
  [ $((now - $(cat born))) -gt @SECONDS@ ] && why="its time is up"
  if [ $((now - $(stat -c %Y seen))) -gt 1800 ] && ! kill -0 "$(cat job.pid 2> /dev/null)" 2> /dev/null; then
    why="nobody has asked after it and no job runs"
  fi
  [ -z "$why" ] && continue
  echo "$(date -u '+%F %T') stopping: $why (Vast answers $(vast -X PUT -H 'Content-Type: application/json' --data '{"state":"stopped"}'))"
  sleep 270
done
END
setsid nohup bash guard.sh > guard.log 2>&1 < /dev/null &
