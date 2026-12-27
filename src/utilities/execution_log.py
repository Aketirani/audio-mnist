from contextlib import contextmanager
from time import perf_counter


def duration(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"


def log_value(label, value):
    print(f"{label:<24}: {value}", flush=True)


def log_progress(completed, total, interval):
    """Report each crossed progress milestone using the actual completed count."""
    if completed * 100 // (total * interval) > (completed - 1) * 100 // (total * interval):
        print(f"Progress: {completed / total:>4.0%} ({completed:,}/{total:,})", flush=True)


class ExecutionLog:
    """Track and print the duration of each executed section."""

    def __init__(self):
        self.started = perf_counter()
        self.sections = []

    def banner(self, title):
        print(f"{'=' * 60}\n{title:^60}\n{'=' * 60}", flush=True)

    @contextmanager
    def section(self, name):
        print(f"\n[{len(self.sections) + 1:02}] {name.upper()}\n{'-' * 60}", flush=True)
        started = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - started
            self.sections.append((name, elapsed))
            print()
            log_value("Duration", duration(elapsed))

    def summary(self, status):
        print()
        self.banner("EXECUTION SUMMARY")
        for name, elapsed in self.sections:
            log_value(name, duration(elapsed))
        print("-" * 60)
        log_value("Total execution time", duration(perf_counter() - self.started))
        log_value("Status", status)
        print("=" * 60, flush=True)
