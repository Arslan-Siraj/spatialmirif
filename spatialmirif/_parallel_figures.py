"""Internal bounded Matplotlib figure export using independent processes."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing as mp
import pickle
import time
import warnings


def _save_figure(fig, paths, dpi):
    start = time.perf_counter()
    for path in paths:
        fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    return time.perf_counter() - start


def _save_serialized_figure(payload, paths, dpi, rc):
    # Only trusted figures serialized in this process family are accepted.
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    with matplotlib.rc_context(rc=rc):
        fig = pickle.loads(payload)
        try:
            return _save_figure(fig, paths, dpi)
        finally:
            plt.close(fig)


class FigureExporter:
    """Export existing figures; do not alter plot construction or scientific data.

    At most one outstanding figure per worker, plus the figure being built.
    The serialized payload budget does not bound renderer memory or total RSS.
    """
    def __init__(self, workers=1, *, show=False, progress=True, save=True, total=None):
        import matplotlib
        self.workers = int(workers)
        self.show = bool(show)
        self.progress = bool(progress)
        self.save = bool(save)
        self.pool = None
        self.pending = deque()
        self.pending_bytes = 0
        self.seen_paths = set()
        self.payload_limit = 256 * 1024**2
        self.completed = 0
        self.submitted = 0
        self.parallel_jobs = 0
        self.serial_jobs = 0
        self.save_seconds = 0.
        self.started = time.perf_counter()
        self.bar = None
        # GUI display stays in the parent; only the headless Agg backend is
        # eligible, to avoid silently changing the rendering backend.
        if self.workers > 1 and self.save and not self.show:
            if str(matplotlib.get_backend()).lower() == 'agg':
                self.pool = ProcessPoolExecutor(max_workers=self.workers,
                    mp_context=mp.get_context('spawn'))
            else:
                warnings.warn('Parallel figure export requires Agg; using serial export')
        if self.progress and self.save:
            try:
                from tqdm.auto import tqdm
                self.bar = tqdm(desc='Workflow 5: diagnostic figures', unit='figure', total=total)
            except ImportError:
                pass

    def _finished(self, name, seconds):
        self.completed += 1
        self.save_seconds += seconds
        if self.bar is not None:
            self.bar.set_postfix_str(name, refresh=False)
            self.bar.update(1)
        elif self.progress:
            print(f'Exported diagnostic figure {self.completed}: {name}', flush=True)

    def _drain_one(self):
        future, size, name = self.pending.popleft()
        self.pending_bytes -= size
        self._finished(name, future.result())

    def submit(self, fig, paths, dpi):
        import matplotlib
        paths = tuple(paths)
        name = paths[0].stem if paths else 'figure'
        self.submitted += 1
        # Preserve serial overwrite order if a configuration repeats a name.
        if self.seen_paths.intersection(paths):
            while self.pending:
                self._drain_one()
        self.seen_paths.update(paths)
        if self.pool is not None:
            # Keep Matplotlib rc settings identical to the parent, including
            # fonts, PDF settings and savefig parameters. Backend stays Agg.
            rc = dict(matplotlib.rcParams)
            rc.pop('backend', None)
            try:
                payload = pickle.dumps(fig, protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dumps(rc, protocol=pickle.HIGHEST_PROTOCOL)
            except (TypeError, AttributeError, pickle.PicklingError):
                payload = None
            if payload is not None and len(payload) <= self.payload_limit:
                while self.pending and (len(self.pending) >= self.workers or
                       self.pending_bytes + len(payload) > self.payload_limit):
                    self._drain_one()
                f = self.pool.submit(_save_serialized_figure, payload, paths, dpi, rc)
                self.pending.append((f, len(payload), name))
                self.pending_bytes += len(payload)
                self.parallel_jobs += 1
                # Collect completed jobs without blocking on unfinished jobs.
                while self.pending and self.pending[0][0].done():
                    self._drain_one()
                return
        # Do not render a large fallback figure alongside queued workers.
        while self.pending:
            self._drain_one()
        self.serial_jobs += 1
        self._finished(name, _save_figure(fig, paths, dpi))

    def close(self, *, failed=False):
        try:
            if not failed:
                while self.pending:
                    self._drain_one()
        finally:
            try:
                if self.pool is not None:
                    self.pool.shutdown(wait=True, cancel_futures=True)
            finally:
                if self.bar is not None:
                    self.bar.close()
        if not failed and self.progress and self.save:
            print(f'Diagnostic figure export: {self.completed} figures; '
                  f'{self.parallel_jobs} process jobs, {self.serial_jobs} serial jobs; '
                  f'{self.save_seconds:.3f}s summed save time', flush=True)


@contextmanager
def figure_exporter(**kwargs):
    exporter = FigureExporter(**kwargs)
    try:
        yield exporter
    except BaseException:
        exporter.close(failed=True)
        raise
    else:
        exporter.close()
