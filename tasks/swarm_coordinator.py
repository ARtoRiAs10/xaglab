#!/usr/bin/env python3
"""
Swarm Coordinator - Starts and manages all agents.

Can run agents sequentially or in parallel (with proper resource management).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

# Add xaglab to path
sys.path.insert(0, '/home/ubuntu/main_GA/xaglab')


def run_agent_a(slots=None, seeds=None, hours=1.5):
    """Run Agent A (LNS Search) - best on Colab/GPU."""
    cmd = [
        sys.executable, 'tasks/A1_lns_search.py',
        '--slots', slots or 'all',
        '--seeds', seeds or '42,123,456,789,999',
        '--hours', str(hours),
        '--output', 'artifacts/lns'
    ]
    print(f"Starting Agent A: {' '.join(cmd)}")
    return subprocess.Popen(cmd, cwd='/home/ubuntu/main_GA/xaglab')


def run_agent_b(command='test', slot=0):
    """Run Agent B (Scheduler) - runs locally."""
    cmd = [
        sys.executable, 'tasks/B1_pebbling_scheduler.py',
        command,
        '--slot', str(slot)
    ]
    print(f"Starting Agent B: {' '.join(cmd)}")
    return subprocess.Popen(cmd, cwd='/home/ubuntu/main_GA/xaglab')


def run_agent_c(command='verify_all', slot=None):
    """Run Agent C (Verification) - best on Colab/GPU."""
    cmd = [
        sys.executable, 'tasks/C1_verify.py',
        command,
        '--input', 'artifacts/schedules',
        '--factorization', '/tmp/qcc_newout/picks92/factorizations/92b0162b6037.npz',
        '--output', 'artifacts/verify'
    ]
    if slot is not None:
        cmd.extend(['--slot', str(slot)])
    print(f"Starting Agent C: {' '.join(cmd)}")
    return subprocess.Popen(cmd, cwd='/home/ubuntu/main_GA/xaglab')


def run_monitor():
    """Run monitoring dashboard."""
    cmd = [sys.executable, 'tasks/monitor.py', '--watch']
    return subprocess.Popen(cmd, cwd='/home/ubuntu/main_GA/xaglab')


def run_pipeline_sequential():
    """Run full pipeline sequentially: A → B → C."""
    print("=" * 60)
    print("SEQUENTIAL PIPELINE: A → B → C")
    print("=" * 60)
    
    # Phase 1: Agent A - LNS Search
    print("\n[Phase 1/3] Starting Agent A: LNS Search on all 15 slots...")
    proc_a = run_agent_a(hours=1.5)
    proc_a.wait()
    if proc_a.returncode != 0:
        print("Agent A failed!")
        return False
    print("✅ Agent A completed")
    
    # Phase 2: Agent B - Compile each slot
    print("\n[Phase 2/3] Starting Agent B: Compiling optimized circuits...")
    # For now just test the scheduler
    proc_b = run_agent_b('test')
    proc_b.wait()
    if proc_b.returncode != 0:
        print("Agent B test failed!")
        return False
    print("✅ Agent B scheduler test passed")
    
    # Phase 3: Agent C - Verify
    print("\n[Phase 3/3] Starting Agent C: Verification...")
    proc_c = run_agent_c('verify_all')
    proc_c.wait()
    if proc_c.returncode != 0:
        print("Agent C failed!")
        return False
    print("✅ Agent C completed")
    
    return True


def run_pipeline_parallel():
    """Run agents in parallel with coordination."""
    print("=" * 60)
    print("PARALLEL PIPELINE: A || B || C (with handoffs)")
    print("=" * 60)
    
    processes = {}
    
    # Start Agent A first (it produces inputs for B)
    print("\nStarting Agent A (LNS Search)...")
    processes['A'] = run_agent_a(hours=1.5)
    
    # Start monitor
    print("Starting Monitor...")
    processes['monitor'] = run_monitor()
    
    # Wait for Agent A to produce some results, then start B
    # In practice, you'd run A on Colab, B locally, C on Colab
    print("\n⚠️  For true parallel execution:")
    print("   - Run Agent A on Colab GPU (15 slots × 5 seeds)")
    print("   - Run Agent B locally (scheduler development)")
    print("   - Run Agent C on Colab (verification)")
    print("\nThis coordinator runs sequentially for demo.")
    
    # Wait for A
    processes['A'].wait()
    print("✅ Agent A done")
    
    # Start B
    print("Starting Agent B (Scheduler)...")
    processes['B'] = run_agent_b('test')
    processes['B'].wait()
    print("✅ Agent B done")
    
    # Start C
    print("Starting Agent C (Verification)...")
    processes['C'] = run_agent_c('verify_all')
    processes['C'].wait()
    print("✅ Agent C done")
    
    # Stop monitor
    if 'monitor' in processes:
        processes['monitor'].terminate()
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Swarm Coordinator')
    parser.add_argument('mode', choices=['sequential', 'parallel', 'agent_a', 'agent_b', 'agent_c', 'monitor'],
                       help='Execution mode')
    parser.add_argument('--slots', type=str, default='all', help='Slots for Agent A')
    parser.add_argument('--seeds', type=str, default='42,123,456,789,999', help='Seeds for Agent A')
    parser.add_argument('--hours', type=float, default=1.5, help='Hours per LNS run')
    parser.add_argument('--slot', type=int, default=0, help='Slot for Agent B/C')
    parser.add_argument('--command', type=str, default='test', help='Command for Agent B')
    args = parser.parse_args()

    # Create artifacts directories
    for d in ['artifacts/lns', 'artifacts/schedules', 'artifacts/verify', 'artifacts/status']:
        Path(d).mkdir(parents=True, exist_ok=True)

    if args.mode == 'sequential':
        success = run_pipeline_sequential()
        sys.exit(0 if success else 1)
    
    elif args.mode == 'parallel':
        success = run_pipeline_parallel()
        sys.exit(0 if success else 1)
    
    elif args.mode == 'agent_a':
        proc = run_agent_a(args.slots, args.seeds, args.hours)
        proc.wait()
        sys.exit(proc.returncode)
    
    elif args.mode == 'agent_b':
        proc = run_agent_b(args.command, args.slot)
        proc.wait()
        sys.exit(proc.returncode)
    
    elif args.mode == 'agent_c':
        proc = run_agent_c('verify' if args.slot is not None else 'verify_all', args.slot)
        proc.wait()
        sys.exit(proc.returncode)
    
    elif args.mode == 'monitor':
        run_monitor()


if __name__ == '__main__':
    main()