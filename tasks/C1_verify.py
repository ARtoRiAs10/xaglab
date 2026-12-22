#!/usr/bin/env python3
"""
Agent C: Verification Loop

Tests emitted circuits via official verifier, reports pass/fail + score.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Add xaglab to path
sys.path.insert(0, '/home/ubuntu/main_GA/xaglab')

from xaglab.verify import gate, replay_circuit, target_table_from_kickmix


class ValidCareMask:
    def __init__(self, num_valid=1219):
        self.num_valid = num_valid
    def get(self, addr, bit):
        return addr < self.num_valid
    def cared_addresses(self):
        return list(range(self.num_valid))


def verify_circuit(kmb_path, factorization_path, seed=1, shots=64):
    """Verify a circuit using official verifier."""
    print(f"Verifying {kmb_path}...")
    
    # First run replay check
    target = target_table_from_kickmix(kmb_path, seed=seed, num_valid=1219)
    res = replay_circuit(kmb_path, target=target, num_valid=1219, shots_per_address=1, seed=seed)
    
    replay_result = {
        "passed": res.passed,
        "reason": res.reason,
        "details": res.details,
        "first_bad_address": res.first_bad_address,
        "first_bad_bit": res.first_bad_bit
    }
    
    if not res.passed:
        print(f"  Replay: FAIL - {res.reason}")
        return {"replay": replay_result, "official": None}
    
    print(f"  Replay: PASS")
    
    # Run official verify
    print(f"  Running official verify (seed={seed}, shots={shots})...")
    passed, reasons, rec = gate(
        kmb_path, 
        factorization=factorization_path, 
        seed=seed, 
        shots_per_address=shots
    )
    
    official_result = {
        "passed": passed,
        "reasons": reasons,
        "score": rec.score,
        "status": rec.status,
        "lambda_eff": rec.lambda_eff,
        "error_1": rec.error_1,
        "error_2": rec.error_2,
        "Lambda": rec.Lambda,
        "E_gap": rec.E_gap,
        "T_total": rec.T_total,
        "Q_total": rec.Q_total,
        "angles_qubits": rec.angles_qubits,
        "angles_toffoli_per_pass": rec.angles_toffoli_per_pass,
        "per_slot_L": rec.per_slot_L,
        "circuit_sha256": rec.circuit_sha256,
        "raw": rec.raw
    }
    
    if passed:
        print(f"  Official: PASS - Score: {rec.score:.6f}, L/pass: {rec.angles_toffoli_per_pass:.2f}")
    else:
        print(f"  Official: FAIL - {reasons}")
    
    return {"replay": replay_result, "official": official_result}


def verify_slot(slot, input_dir, factorization_path, output_dir):
    """Verify all circuits for a slot."""
    kmb_files = sorted(input_dir.glob(f'slot_{slot}_*.kmb'))
    if not kmb_files:
        kmb_files = sorted(input_dir.glob(f'*slot_{slot}*.kmb'))
    
    results = {}
    for kmb in kmb_files:
        print(f"\n=== Verifying {kmb.name} ===")
        result = verify_circuit(str(kmb), factorization_path)
        results[kmb.name] = result
    
    # Save results
    output_file = output_dir / f'slot_{slot}_verify.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Agent C: Verification Loop')
    parser.add_argument('command', choices=['verify', 'verify_all', 'score'], 
                       help='Command to run')
    parser.add_argument('--input', type=str, default='artifacts/schedules', 
                       help='Input directory with .kmb circuits')
    parser.add_argument('--factorization', type=str, 
                       default='/tmp/qcc_newout/picks92/factorizations/92b0162b6037.npz',
                       help='Factorization file for official verify')
    parser.add_argument('--output', type=str, default='artifacts/verify', 
                       help='Output directory for results')
    parser.add_argument('--slot', type=int, help='Specific slot to verify')
    parser.add_argument('--seed', type=int, default=1, help='Verification seed')
    parser.add_argument('--shots', type=int, default=64, help='Shots per address')
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Update status
    status_file = Path('artifacts/status/agent_c_status.json')
    status_file.parent.mkdir(parents=True, exist_ok=True)

    if args.command == 'verify':
        if args.slot is None:
            print("Error: --slot required for verify command")
            return
        
        with open(status_file, 'w') as f:
            json.dump({
                "agent": "C",
                "status": "running",
                "current_task": "C1_verify",
                "progress": {"slot": args.slot},
                "last_update": time.strftime('%Y-%m-%dT%H:%M:%SZ'),
                "next_action": "continue"
            }, f, indent=2)
        
        results = verify_slot(args.slot, input_dir, args.factorization, output_dir)
        print(f"\nResults saved to {output_dir}/slot_{args.slot}_verify.json")
    
    elif args.command == 'verify_all':
        with open(status_file, 'w') as f:
            json.dump({
                "agent": "C",
                "status": "running",
                "current_task": "C1_verify_all",
                "progress": {"slots": "0-14"},
                "last_update": time.strftime('%Y-%m-%dT%H:%M:%SZ'),
                "next_action": "continue"
            }, f, indent=2)
        
        all_results = {}
        for slot in range(15):
            print(f"\n=== Slot {slot} ===")
            results = verify_slot(slot, input_dir, args.factorization, output_dir)
            all_results[f'slot_{slot}'] = results
        
        # Save combined results
        with open(output_dir / 'all_verify_results.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # Summary
        passed_count = 0
        total_count = 0
        for slot_results in all_results.values():
            for kmb_name, result in slot_results.items():
                total_count += 1
                if result.get('official', {}).get('passed', False):
                    passed_count += 1
        
        print(f"\n=== SUMMARY ===")
        print(f"Total verified: {total_count}")
        print(f"Passed: {passed_count}")
        print(f"Failed: {total_count - passed_count}")
    
    elif args.command == 'score':
        # Compute projected GM score from per-slot L
        pass

    with open(status_file, 'w') as f:
        json.dump({
            "agent": "C",
            "status": "done",
            "current_task": args.command,
            "last_update": time.strftime('%Y-%m-%dT%H:%M:%SZ'),
            "next_action": "report_to_A_B"
        }, f, indent=2)


if __name__ == '__main__':
    import time
    main()