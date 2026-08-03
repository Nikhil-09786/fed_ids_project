"""
CLI entrypoint tying the whole framework together.

Usage:
    python main.py --mode centralized
    python main.py --mode federated
    python main.py --mode realtime
    python main.py --mode benchmark
    python main.py --mode all
"""

import argparse


def run_centralized():
    import train_centralized
    return train_centralized.main()


def run_federated():
    import train_federated
    return train_federated.main()


def run_realtime():
    import realtime_inference
    return realtime_inference.main()


def run_benchmark():
    from experiments import run_comprehensive_benchmark
    return run_comprehensive_benchmark.run_full_benchmark()


def main():
    parser = argparse.ArgumentParser(
        description="Lightweight Federated Explainable Deep Learning Framework "
                     "for Real-Time IoT Intrusion Detection"
    )
    parser.add_argument("--mode", choices=["centralized", "federated", "realtime", "benchmark", "all"],
                         default="all")
    args = parser.parse_args()

    if args.mode in ("centralized", "all"):
        print("\n===== CENTRALIZED BASELINE TRAINING =====")
        run_centralized()

    if args.mode in ("federated", "all"):
        print("\n===== FEDERATED TRAINING (FedAvg) =====")
        run_federated()

    if args.mode in ("realtime", "all"):
        print("\n===== REAL-TIME STREAMING INFERENCE + EXPLANATIONS =====")
        run_realtime()

    if args.mode == "benchmark":
        print("\n===== COMPREHENSIVE SYSTEM BENCHMARK & REPORT GENERATION =====")
        run_benchmark()


if __name__ == "__main__":
    main()
