#!/usr/bin/env python3
"""Stop an existing Isaac worker gracefully before its session exceeds a disk budget."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time


def docker_state(container):
    result = subprocess.run(['docker', 'inspect', container], capture_output=True, text=True)
    if result.returncode:
        return None
    return json.loads(result.stdout)[0]


def size_bytes(directory):
    return int(subprocess.check_output(['du', '-sb', str(directory)], text=True).split()[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container', required=True)
    parser.add_argument('--session', required=True, type=Path)
    parser.add_argument('--limit-gb', type=float, default=100)
    parser.add_argument('--finish-reserve-gb', type=float, default=5)
    parser.add_argument('--status', required=True, type=Path)
    args = parser.parse_args()
    if not 0 < args.finish_reserve_gb < args.limit_gb:
        parser.error('finish reserve must be positive and smaller than the limit')
    session = args.session.resolve(strict=True)
    initial = docker_state(args.container)
    if initial is None or not initial['State']['Running']:
        raise SystemExit('Worker is not running')
    # Bind to this exact container; never stop a replacement worker.
    container_id = initial['Id']
    mounts = initial.get('Mounts', [])
    if not any(session.is_relative_to(Path(m['Source'])) for m in mounts if m['Type'] == 'bind'):
        raise SystemExit('Session is not inside a worker bind mount')
    limit = int(args.limit_gb * 1_000_000_000)
    threshold = limit - int(args.finish_reserve_gb * 1_000_000_000)
    requested = False
    while True:
        state = docker_state(container_id)
        used = size_bytes(session)
        running = state is not None and state['State']['Running']
        if running and not requested and used >= threshold:
            subprocess.run(['docker', 'kill', '--signal', 'TERM', container_id], check=True)
            requested = True
        status = {'updated_at': datetime.now(timezone.utc).isoformat(),
                  'session': str(session), 'container_id': container_id,
                  'session_bytes': used, 'limit_bytes': limit,
                  'stop_threshold_bytes': threshold, 'stop_requested': requested,
                  'running': running}
        temporary = args.status.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(args.status)
        if not running:
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
