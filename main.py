"""
Main Entrypoint for Privacy-Preserving Cybersecurity Using Federated Learning.
Based on Research Report: 'Federated_Learning_Privacy_Cybersecurity_Research.pdf'

Provides a comprehensive command-line interface to execute:
1. Paper Experiments (Section 8: Reproduce Table 7 & Figure 2)
2. Attack & Defense Validations (Section 5 & 7: Poisoning, Krum, Secure Aggregation, MIA, Canary)
3. End-to-End Reference Architecture Pipeline
"""

import argparse
import sys
import os

from experiments.run_paper_experiments import run_reproducible_paper_experiments
from experiments.run_attack_defense import run_adversarial_attack_defense_suite
from data.synthetic_intrusion import generate_cybersecurity_dataset
from fl_core.client import FederatedClient
from fl_core.server import FederatedServer
from fl_core.differential_privacy import DPMechanism
from governance.privacy_accountant import ConsortiumPrivacyAccountant
from governance.canary_monitor import CanaryMonitor


def run_custom_consortium_pipeline(
    rounds: int = 20,
    aggregation: str = "krum",
    use_secagg: bool = False,
    noise_multiplier: float = 0.5,
    clipping_norm: float = 1.0,
    has_malicious_client: bool = True,
    max_epsilon: float = 50.0
):
    print("\n" + "=" * 75)
    print("RUNNING CUSTOM PRIVACY-PRESERVING FEDERATED CONSORTIUM PIPELINE")
    print("=" * 75)
    print(f"Configuration:")
    print(f"  - Rounds:                 {rounds}")
    print(f"  - Aggregation Rule:       {aggregation}")
    print(f"  - Secure Aggregation:     {use_secagg}")
    print(f"  - DP Noise Multiplier z:  {noise_multiplier} (Clipping C={clipping_norm})")
    print(f"  - Privacy Quota (max eps):{max_epsilon}")
    print(f"  - Malicious Silo Active:  {has_malicious_client} (Client 4 / IoT Gateway)\n")

    clients_data, X_test, y_test, X_canary, y_canary = generate_cybersecurity_dataset(
        n_clients=5, samples_per_client=120, n_test_samples=3000, random_seed=42
    )

    dp_mech = DPMechanism(clipping_norm=clipping_norm, noise_multiplier=noise_multiplier) if noise_multiplier > 0 else None
    accountant = ConsortiumPrivacyAccountant(max_epsilon=max_epsilon, noise_multiplier=noise_multiplier)
    canary = CanaryMonitor(X_canary, y_canary)

    server = FederatedServer(
        n_features=20,
        aggregation_rule=aggregation,
        use_secure_aggregation=use_secagg,
        central_dp=dp_mech,
        random_seed=42
    )

    clients = [
        FederatedClient(
            client_id=c.org_id,
            name=c.name,
            X_train=c.X_train,
            y_train=c.y_train,
            total_clients=5,
            clipping_norm=clipping_norm,
            is_malicious=(c.org_id == 4 and has_malicious_client),
            malicious_type="model_poison" if (c.org_id == 4 and has_malicious_client) else "none"
        )
        for c in clients_data
    ]

    print(f"{'Round':<6} | {'Test Accuracy':<14} | {'Attack F1':<10} | {'DP Spent (eps)':<15} | {'Canary Status'}")
    print("-" * 75)

    for r in range(1, rounds + 1):
        round_info = server.train_round(clients, round_idx=r, epochs_per_client=3, lr=0.05)
        eval_metrics = server.evaluate(X_test, y_test)
        
        # Privacy accounting
        acc_info = accountant.step_and_check()
        eps_str = f"eps={acc_info['epsilon_spent']:.2f}" if noise_multiplier > 0 else "N/A (no DP)"

        # Canary check
        canary_ok, canary_msg, rollback = canary.inspect_and_checkpoint(r, server.weights, server.bias)
        canary_stat = "Passed" if canary_ok else "ALERT (Degraded)"

        print(f"{r:<6} | {eval_metrics['accuracy']:<14.2%} | {eval_metrics['f1']:<10.3f} | {eps_str:<15} | {canary_stat}")

        if acc_info.get("is_exhausted", False):
            print(f"\n[GOVERNANCE] Privacy budget exhausted at round {r}! Halting training according to consortium rules.")
            break

    final_eval = server.evaluate(X_test, y_test)
    print("-" * 75)
    print(f"Final Global Threat Detection Accuracy: {final_eval['accuracy']:.2%}")
    print(f"Final Attack Class F1 Score:            {final_eval['f1']:.3f}")
    print(f"Attack Class Detection Precision:       {final_eval['precision']:.2%}")
    print(f"Attack Class Detection Recall:          {final_eval['recall']:.2%}")
    print("=" * 75 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Privacy-Preserving Cybersecurity Using Federated Learning")
    parser.add_argument(
        "--mode",
        choices=["paper", "attacks", "custom", "all"],
        default="all",
        help="Execution mode: 'paper' (Table 7 & Figure 2), 'attacks' (Poisoning vs Krum / SecAgg / MIA), 'custom', or 'all'"
    )
    parser.add_argument("--rounds", type=int, default=20, help="Rounds for custom mode")
    parser.add_argument("--aggregation", choices=["fedavg", "krum", "trimmed_mean", "median"], default="krum")
    parser.add_argument("--noise", type=float, default=0.5, help="Noise multiplier z for DP")
    parser.add_argument("--max-epsilon", type=float, default=50.0, help="Consortium max privacy budget")
    parser.add_argument("--secagg", action="store_true", help="Enable Secure Aggregation")

    args = parser.parse_args()

    if args.mode in ("paper", "all"):
        run_reproducible_paper_experiments()

    if args.mode in ("attacks", "all"):
        run_adversarial_attack_defense_suite()

    if args.mode == "custom":
        run_custom_consortium_pipeline(
            rounds=args.rounds,
            aggregation=args.aggregation,
            use_secagg=args.secagg,
            noise_multiplier=args.noise,
            max_epsilon=args.max_epsilon
        )


if __name__ == "__main__":
    main()
