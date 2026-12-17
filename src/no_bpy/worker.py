import hashlib
import importlib
import inspect
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections import OrderedDict
from pathlib import Path

INPUT_NAME = "input"
FOLLOWUP_NAME = "followup"
RESULT_NAME = "result"
CANCEL_NAME = "cancel"
STDOUT_NAME = "stdout"
STDERR_NAME = "stderr"
PROGRESS_PREFIX = "progress: "
START_PREFIX = "start: "
DONE_PREFIX = "done: "
FAILED_PREFIX = "failed: "
STDERR_TAIL_LINES = 10
CANCEL_CHECK_SECONDS = 0.05


WORKER_PACKAGE = "no_bpy"
SOURCE_FOLDER = Path(__file__).parents[1]


class WorkerError(RuntimeError):
    pass


# log files stay locked for a few milliseconds after their process is killed
LOG_UNLOCK_SECONDS = 0.1
LOG_UNLOCK_POLL_SECONDS = 0.001


def remove_folder(folder):
    deadline = time.monotonic() + LOG_UNLOCK_SECONDS
    shutil.rmtree(folder, ignore_errors=True)
    while Path(folder).exists() and time.monotonic() < deadline:
        time.sleep(LOG_UNLOCK_POLL_SECONDS)
        shutil.rmtree(folder, ignore_errors=True)


def last_progress(stdout_path):
    # stdout's last line can be half written while the process runs
    whole_lines = Path(stdout_path).read_text().rpartition("\n")[0]
    for line in reversed(whole_lines.splitlines()):
        if line.startswith(PROGRESS_PREFIX):
            return float(line.split()[1])
    return 0.0


def stderr_tail(stderr_path):
    lines = Path(stderr_path).read_text(errors="replace").splitlines()
    return " ".join(lines[-STDERR_TAIL_LINES:]).strip()


class _ResultUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == WORKER_PACKAGE or module.startswith(WORKER_PACKAGE + "."):
            module = __package__ + module[len(WORKER_PACKAGE) :]
        return super().find_class(module, name)


class _InputUnpickler(pickle.Unpickler):
    def __init__(self, file, caller_package):
        super().__init__(file)
        self._caller_package = caller_package

    def find_class(self, module, name):
        if module == self._caller_package or module.startswith(
            self._caller_package + "."
        ):
            module = WORKER_PACKAGE + module[len(self._caller_package) :]
        return super().find_class(module, name)


def start_logged(args, folder, env, stdin=None):
    try:
        # processes stall once their unread stdout pipe fills up, and files never fill
        with (
            (folder / STDOUT_NAME).open("wb") as stdout,
            (folder / STDERR_NAME).open("wb") as stderr,
        ):
            return subprocess.Popen(
                args,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except OSError:
        remove_folder(folder)
        raise


def stop_process(process, folder):
    if process.poll() is None:
        process.kill()
        process.wait()
    remove_folder(folder)


def python_process(import_folders):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, import_folders))}
    # blender's -I minus -E, which ignores PYTHONPATH
    return [sys.executable, "-s", "-P"], env


class WorkerProcess:
    def __init__(self, function, *args, **kwargs):
        self._folder = Path(tempfile.mkdtemp(prefix="uvgami-worker-"))
        module = WORKER_PACKAGE + function.__module__[len(__package__) :]
        call = (module, function.__name__, args, kwargs)
        (self._folder / INPUT_NAME).write_bytes(
            pickle.dumps(__package__, pickle.HIGHEST_PROTOCOL)
            + pickle.dumps(call, pickle.HIGHEST_PROTOCOL)
        )
        python_command, env = python_process([SOURCE_FOLDER])
        run_worker = f"import sys; from {WORKER_PACKAGE}.worker import run_in_worker; run_in_worker(sys.argv[1])"
        command = [*python_command, "-c", run_worker, str(self._folder)]
        waits_for_input = "receive" in inspect.signature(function).parameters
        self.process = start_logged(
            command,
            self._folder,
            env,
            stdin=subprocess.PIPE if waits_for_input else subprocess.DEVNULL,
        )

    def send_input(self, value):
        with (self._folder / FOLLOWUP_NAME).open("wb") as file:
            pickle.dump(value, file, pickle.HIGHEST_PROTOCOL)
        self.process.stdin.close()

    def done(self):
        return self.process.poll() is not None

    @property
    def progress(self):
        return last_progress(self._folder / STDOUT_NAME)

    def result(self):
        code = self.process.wait()
        try:
            result_path = self._folder / RESULT_NAME
            if code != 0 or not result_path.is_file():
                detail = stderr_tail(self._folder / STDERR_NAME)
                raise WorkerError(f"worker exited {code}: {detail}")
            with result_path.open("rb") as file:
                succeeded, value = _ResultUnpickler(file).load()
            traceback_text = (self._folder / STDERR_NAME).read_text(errors="replace")
        finally:
            self.close()
        if not succeeded:
            value.add_note(f"worker traceback: {traceback_text}")
            raise value
        return value

    def cancel(self):
        if self._folder.is_dir():
            (self._folder / CANCEL_NAME).touch()

    def close(self):
        stop_process(self.process, self._folder)
        if self.process.stdin is not None:
            self.process.stdin.close()


CACHED_RESULT_COUNT = 8
_cached_results = OrderedDict()


def task_key(inputs):
    return hashlib.blake2b(pickle.dumps(inputs, pickle.HIGHEST_PROTOCOL)).digest()


class CachedTask:
    def __init__(self, inputs, start, *, from_cache=None):
        self._key = task_key(inputs)
        cached = _cached_results.get(self._key)
        if cached is not None:
            value = pickle.loads(cached)
            self._cached = value if from_cache is None else from_cache(value)
            if from_cache is None or self._cached is not None:
                _cached_results.move_to_end(self._key)
                self._task = None
                return
        self._task = start()

    def done(self):
        return self._task is None or self._task.done()

    @property
    def progress(self):
        return 1.0 if self._task is None else self._task.progress

    def result(self):
        if self._task is None:
            return self._cached
        value = self._task.result()
        _cached_results[self._key] = pickle.dumps(value, pickle.HIGHEST_PROTOCOL)
        if len(_cached_results) > CACHED_RESULT_COUNT:
            _cached_results.popitem(last=False)
        return value

    def cancel(self):
        if self._task is not None:
            self._task.cancel()

    def close(self):
        if self._task is not None:
            self._task.close()


def cached_worker(function, *args, **kwargs):
    return CachedTask(
        (function.__module__, function.__name__, args, kwargs),
        lambda: WorkerProcess(function, *args, **kwargs),
    )


def _cancel_requested(folder):
    cancel_path = folder / CANCEL_NAME
    state = {"cancelled": False, "checked_at": float("-inf")}

    def cancelled():
        now = time.monotonic()
        if not state["cancelled"] and now - state["checked_at"] > CANCEL_CHECK_SECONDS:
            state["checked_at"] = now
            state["cancelled"] = cancel_path.exists()
        return state["cancelled"]

    return cancelled


def _print_progress(fraction):
    print(f"{PROGRESS_PREFIX}{fraction}", flush=True)


def run_in_worker(folder):
    folder = Path(folder)
    with (folder / INPUT_NAME).open("rb") as file:
        caller_package = pickle.load(file)
        module, name, args, kwargs = _InputUnpickler(file, caller_package).load()
    function = getattr(importlib.import_module(module), name)
    parameters = inspect.signature(function).parameters
    if "cancelled" in parameters:
        kwargs["cancelled"] = _cancel_requested(folder)
    if "progress" in parameters:
        kwargs["progress"] = _print_progress
    if "receive" in parameters:

        def receive():
            sys.stdin.buffer.read()
            with (folder / FOLLOWUP_NAME).open("rb") as file:
                return _InputUnpickler(file, caller_package).load()

        kwargs["receive"] = receive
    try:
        outcome = (True, function(*args, **kwargs))
    except Exception as error:
        traceback.print_exc()
        outcome = (False, error)
    (folder / RESULT_NAME).write_bytes(pickle.dumps(outcome, pickle.HIGHEST_PROTOCOL))
