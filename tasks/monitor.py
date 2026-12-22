#!/usr/bin/env python3
"""
Multi-Agent Swarm Monitor

Shows status of all agents, task queue, and progress.
Run in a separate terminal to monitor progress.
"""

import json
import os
import sys
import time
from pathlib import Path

# Add xaglab to path
sys.path.insert(0, '/home/ubuntu/main_GA/xaglab')


def read_status(agent):
    """Read agent status file."""
    status_file = Path(f'artifacts/status/agent_{agent.lower()}_status.json')
    if status_file.exists():
        try:
            with open(status_file) as f:
                return json.load(f)
        except:
            return {"status": "error", "error": "Failed to parse"}
    return {"status": "unknown", "error": "No status file"}


def read_task_queue():
    """Read task queue."""
    queue_file = Path('artifacts/status/task_queue.json')
    if queue_file.exists():
        try:
            with open(queue_file) as f:
                return json.load(f)
        except:
            return {}
    return {}


def read_lns_summary():
    """Read LNS summary."""
    summary_file = Path('artifacts/lns/summary.json')
    if summary_file.exists():
        try:
            with open(summary_file) as f:
                return json.load(f)
        except:
            return {}
    return {}


def format_status(agent, status):
    """Format agent status for display."""
    icon = {
        "running": "🟢",
        "idle": "⚪",
        "blocked": "🔴",
        "done": "✅",
        "error": "❌",
        "unknown": "❓"
    }.get(status.get('status', 'unknown'), "❓")
    
    current = status.get('current_task', 'none')
    progress = status.get('progress', {})
    last_update = status.get('last_update', 'never')
    next_action = status.get('next_action', 'none')
    
    progress_str = ", ".join(f"{k}={v}" for k, v in progress.items()) if progress else "none"
    
    return f"{icon} Agent {agent.upper()}: {status.get('status', 'unknown').upper()} | Task: {current} | Progress: {progress_str} | Next: {next_action} | Updated: {last_update}"


def print_dashboard():
    """Print monitoring dashboard."""
    os.system('clear' if os.name == 'posix' else 'cls')
    
    print("=" * 80)
    print("MULTI-AGENT SWARM MONITOR - Quantum Circuit Compilation")
    print("=" * 80)
    print()
    
    # Agent statuses
    print("AGENT STATUS:")
    print("-" * 80)
    for agent in ['A', 'B', 'C']:
        status = read_status(agent)
        print(format_status(agent, status))
    print()
    
    # LNS Summary
    lns = read_lns_summary()
    if lns:
        print("LNS SEARCH SUMMARY (Agent A):")
        print("-" * 80)
        print(f"  Timestamp: {lns.get('timestamp', 'N/A')}")
        print(f"  Total runs: {lns.get('total_runs', 0)}")
        print(f"  Total reduction: {lns.get('total_reduction', 0)} CCX")
        print(f"  Target for 34.0: 198 CCX reduction")
        print(f"  Target for 34.5: 465 CCX reduction")
        if 'best_per_slot' in lns:
            for slot, best in lns['best_per_slot'].items():
                print(f"  Slot {slot}: best={best['best_nodes']} (reduction={best['reduction']}), deletable={best['deletable_count']}")
        print()
    
    # Artifacts count
    print("ARTIFACTS:")
    print("-" * 80)
    for subdir in ['lns', 'schedules', 'verify']:
        path = Path(f'artifacts/{subdir}')
        if path.exists():
            files = list(path.glob('*'))
            print(f"  {subdir}/: {len(files)} files")
        else:
            print(f"  {subdir}/: missing")
    print()
    
    # Task queue
    queue = read_task_queue()
    if queue:
        print("TASK QUEUE:")
        print("-" * 80)
        for task_id, task in queue.items():
            print(f"  {task_id}: {task.get('description', 'No description')} [{task.get('status', 'pending')}]")
        print()


def watch_loop(interval=5):
    """Continuous monitoring loop."""
    try:
        while True:
            print_dashboard()
            print(f"\nRefreshing in {interval}s... (Ctrl+C to exit)")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nMonitor stopped.")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Multi-Agent Swarm Monitor')
    parser.add_argument('--watch', action='store_true', help='Continuous monitoring')
    parser.add_argument('--interval', type=int, default=5, help='Refresh interval (seconds)')
    args = parser.parse_args()
    
    if args.watch:
        watch_loop(args.interval)
    else:
        print_dashboard()


if __name__ == '__main__':
    main()