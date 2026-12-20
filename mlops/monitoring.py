
from collections import deque
from threading import Lock


class PredictionMonitor:

    def __init__(self):
        self.total_predictions = 0
        self.total_errors = 0

        # Store the last 100 cancellation flags
        self.cancel_flags = deque(maxlen=100)

        # Store recent prediction latencies
        self.latencies = deque(maxlen=1000)

        self.lock = Lock()

    def record_prediction(self, endpoint, latency_ms, flag=None):

        with self.lock:
            self.total_predictions += 1
            self.latencies.append(float(latency_ms))

            if endpoint == "/predict/cancel-risk" and flag is not None:
                self.cancel_flags.append(int(flag))

    def record_error(self):

        with self.lock:
            self.total_errors += 1

    def get_metrics(self):

        with self.lock:

            flagged_share = (
                sum(self.cancel_flags) / len(self.cancel_flags)
                if self.cancel_flags
                else 0.0
            )

            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flagged_share_last_100": flagged_share,
                "latencies_ms": list(self.latencies)
            }


# Create one shared monitoring instance
monitor = PredictionMonitor()
