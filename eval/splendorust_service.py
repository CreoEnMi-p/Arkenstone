"""Launch SplendoRust's single-checkpoint service with a blocking request queue."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import queue
import sys
from types import SimpleNamespace


class BlockingQueue(queue.Queue):
    def get_nowait(self):
        # The upstream loop calls this only for the first request in a batch.
        # One checkpoint is served, so the first request can wake the service.
        return self.get()


def main():
    if len(sys.argv) < 2 or sys.argv.count("--model") != 1:
        raise SystemExit("expected an upstream entry point and exactly one --model")
    entry = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(entry.parent))
    spec = spec_from_file_location("upstream_splendorust_service", entry)
    service = module_from_spec(spec)
    spec.loader.exec_module(service)
    service.queue = SimpleNamespace(Queue=BlockingQueue, Empty=queue.Empty)
    service.main()


if __name__ == "__main__":
    main()
