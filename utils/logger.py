"""
Simple experiment logger: prints to console and appends to a CSV/log file
so both centralized and federated training runs leave an audit trail.
"""

import os
import csv
import time
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class ExperimentLogger:
    def __init__(self, name="experiment"):
        self.name = name
        self.log_path = os.path.join(config.LOG_DIR, f"{name}.csv")
        self._header_written = os.path.exists(self.log_path)

    def log(self, **kwargs):
        kwargs["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        line = " | ".join(f"{k}={v}" for k, v in kwargs.items())
        print(f"[{self.name}] {line}")

        write_header = not self._header_written
        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(kwargs.keys()))
            if write_header:
                writer.writeheader()
                self._header_written = True
            writer.writerow(kwargs)
