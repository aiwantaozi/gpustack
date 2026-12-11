"""Read the runner's configuration before importing its services."""

import pickle
import sys


def main() -> None:
    """Start the evaluation runner with the configuration from its parent."""
    payload = sys.stdin.buffer.read()
    from gpustack.server.post_training_eval_runner import run_eval_runner

    run_eval_runner(pickle.loads(payload), parent_pid=int(sys.argv[1]))


if __name__ == "__main__":
    main()
