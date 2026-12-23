"""Diagnose nested grad_tape scopes and shared arena memory retention."""

import argparse
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path


def build_workload(batch_size=64):
    import numpy as np

    from nova.src.backend.core import Tensor
    from nova.src.blocks.activations import ReLU
    from nova.src.blocks.core import InputBlock
    from nova.src.blocks.core.linear import Linear
    from nova.src.blocks.regularisation import Dropout
    from nova.src.losses import MeanSquaredError
    from nova.src.models import Model

    np.random.seed(42)

    inp = InputBlock((None, 10))
    x = Linear(100, "random_normal")(inp)
    x = ReLU()(x)
    x = Dropout(0.5)(x)
    x = Linear(10, "random_normal")(x)
    out = ReLU()(x)
    model = Model(inputs=[inp], outputs=[out])

    X = np.random.randn(batch_size, 10).astype(np.float32)
    Y = 2 * X + 1 + 0.1 * np.random.randn(batch_size, 10).astype(
        np.float32
    )
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)

    # Construct the inputs outside either tape.
    xb = Tensor(X)
    yb = Tensor(Y)

    return model, MeanSquaredError(), xb, yb


def test_nested_backward(batch_size):
    """Test whether the outer tape can still run after the inner tape exits."""
    from nova.src.backend.core import grad_tape

    model, loss_fn, xb, yb = build_workload(batch_size)

    print("\n--- Nested backward test ---", flush=True)

    with grad_tape():
        outer_pred = model(xb)
        outer_loss = loss_fn(outer_pred, yb)

        print("Outer forward completed", flush=True)

        with grad_tape():
            inner_pred = model(xb)
            inner_loss = loss_fn(inner_pred, yb)

            inner_loss.backward()
            print("Inner backward completed", flush=True)

            del inner_loss, inner_pred

        print("Inner tape exited; attempting outer backward", flush=True)

        outer_loss.backward()

        print("Outer backward completed", flush=True)

        del outer_loss, outer_pred

    print("Both tapes exited successfully", flush=True)
    print("Note: successful execution does not verify gradient correctness.")


def test_arena_memory(nested, iterations, report_every, batch_size):
    """Compare inner tape iterations with and without a holding outer scope."""
    import psutil

    from nova.src.backend.core import grad_tape

    model, loss_fn, xb, yb = build_workload(batch_size)
    process = psutil.Process(os.getpid())

    def memory_mb():
        # RSS includes native C++ allocations, unlike tracemalloc.
        return process.memory_info().rss / (1024**2)

    # Warm up the model and allocator before measuring.
    with grad_tape():
        y_pred = model(xb)
        loss = loss_fn(y_pred, yb)
        loss.backward()
        del loss, y_pred

    baseline = memory_mb()
    peak_sampled = baseline
    mode = "NESTED" if nested else "CONTROL"

    print(f"\n--- Arena memory test: {mode} ---", flush=True)
    print(f"Baseline RSS: {baseline:.2f} MiB", flush=True)

    # In nested mode the outer tape stays active, keeping active_tapes_ > 0.
    # In control mode there is no outer tape, so each inner exit can reset.
    with (grad_tape() if nested else nullcontext()):
        for i in range(1, iterations + 1):
            with grad_tape():
                y_pred = model(xb)
                loss = loss_fn(y_pred, yb)
                loss.backward()

                # Do not intentionally retain tape-local tensors across exit.
                del loss, y_pred

            # No optimizer step or other tensor operations here: an active
            # outer tape could record them and confound the test.
            if i == 1 or i % report_every == 0 or i == iterations:
                rss = memory_mb()
                peak_sampled = max(peak_sampled, rss)
                print(
                    f"Iteration {i:4d} | "
                    f"RSS: {rss:9.2f} MiB | "
                    f"Delta: {rss - baseline:+9.2f} MiB",
                    flush=True,
                )

        print(f"Before outer/context exit: {memory_mb():.2f} MiB", flush=True)

    final_rss = memory_mb()

    print(f"After outer/context exit:  {final_rss:.2f} MiB", flush=True)
    print(f"Peak sampled delta:       {peak_sampled - baseline:+.2f} MiB")
    print(f"Final RSS delta:          {final_rss - baseline:+.2f} MiB")
    print("RSS can remain high after reset if backing blocks are retained.")


def run_all(args):
    # Separate processes isolate the control from retained arena capacity
    # and allow other diagnostics to run if a native check aborts one test.
    results = {}
    for mode in ("control", "nested", "backward"):
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--mode",
            mode,
            "--iterations",
            str(args.iterations),
            "--report-every",
            str(args.report_every),
            "--batch-size",
            str(args.batch_size),
        ]
        results[mode] = subprocess.run(cmd, check=False).returncode

    print("\n--- Process exit codes ---")
    for mode, code in results.items():
        print(f"{mode:8s}: {code}")

    return 0 if all(code == 0 for code in results.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "control", "nested", "backward"),
        default="all",
    )
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--report-every", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if min(args.iterations, args.report_every, args.batch_size) < 1:
        parser.error("iterations, report-every and batch-size must be positive")

    if args.mode == "all":
        return run_all(args)
    if args.mode == "backward":
        test_nested_backward(args.batch_size)
    else:
        test_arena_memory(
            nested=args.mode == "nested",
            iterations=args.iterations,
            report_every=args.report_every,
            batch_size=args.batch_size,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
