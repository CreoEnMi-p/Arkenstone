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



class GraphForward:
    """Replay the fixed-size service batch with the same FP32 tensors and weights."""

    def __init__(self, forward):
        self.eager = forward
        self.graph = None
        self.verified_batches = 0

    def __call__(self, model, kind, x, history, pool):
        import torch

        inputs = (x, history, pool)
        if self.graph is None:
            self.inputs = tuple(t.clone() for t in inputs)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.eager(model, kind, *self.inputs)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = self.eager(model, kind, *self.inputs)
        else:
            for destination, source in zip(self.inputs, inputs, strict=True):
                destination.copy_(source)
        self.graph.replay()
        if self.verified_batches < 2:
            reference = self.eager(model, kind, *inputs)
            for expected, actual in zip(reference, self.outputs, strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            self.verified_batches += 1
        return self.outputs


def main():
    if len(sys.argv) < 2 or sys.argv.count("--model") != 1:
        raise SystemExit("expected an upstream entry point and exactly one --model")
    entry = Path(sys.argv.pop(1)).resolve()
    capture = "--capture-fixed-batch" in sys.argv
    if capture:
        sys.argv.remove("--capture-fixed-batch")
    sys.path.insert(0, str(entry.parent))
    spec = spec_from_file_location("upstream_splendorust_service", entry)
    service = module_from_spec(spec)
    spec.loader.exec_module(service)
    service.queue = SimpleNamespace(Queue=BlockingQueue, Empty=queue.Empty)
    if capture:
        service.forward = GraphForward(service.forward)
    service.main()


if __name__ == "__main__":
    main()
