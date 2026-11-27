import subprocess
import tempfile
from pathlib import Path

import numpy

from ..no_bpy.worker import (
    DONE_PREFIX,
    FAILED_PREFIX,
    PROGRESS_PREFIX,
    START_PREFIX,
    STDERR_NAME,
    STDERR_TAIL_LINES,
    STDOUT_NAME,
    remove_folder,
)

SNAPSHOT_BEGIN = "visual_begin:\n"
SNAPSHOT_END = "visual_end:\n"


class EngineProcess:
    def __init__(self, args, env=None):
        self._log_dir = Path(tempfile.mkdtemp(prefix="uvgami-engine-"))
        # partuv stops once its unread stdout buffer is full
        stdout_path = self._log_dir / STDOUT_NAME
        self._stderr_path = self._log_dir / STDERR_NAME
        with stdout_path.open("wb") as stdout, self._stderr_path.open("wb") as stderr:
            self.process = subprocess.Popen(
                args,
                stdout=stdout,
                stdin=subprocess.PIPE,
                stderr=stderr,
                universal_newlines=True,
                env=env,
            )
        self._stdout = stdout_path.open("rb")
        self._unread = b""

    def read_lines(self):
        data = self._unread + self._stdout.read()
        complete = data.rfind(b"\n") + 1
        self._unread = data[complete:]
        text = data[:complete].decode(errors="replace").replace("\r\n", "\n")
        unfinished = text.rfind(SNAPSHOT_BEGIN)
        if unfinished != -1 and text.find(SNAPSHOT_END, unfinished) == -1:
            self._unread = text[unfinished:].encode() + self._unread
            text = text[:unfinished]
        lines = []
        start = 0
        # a snapshot stays one item, a python loop over its lines takes about 15 ms
        while (begin := text.find(SNAPSHOT_BEGIN, start)) != -1:
            end = text.find(SNAPSHOT_END, begin) + len(SNAPSHOT_END)
            lines.extend(line + "\n" for line in text[start:begin].split("\n")[:-1])
            lines.append(text[begin:end])
            start = end
        lines.extend(line + "\n" for line in text[start:].split("\n")[:-1])
        return lines

    def stderr_tail(self):
        text = self._stderr_path.read_text(errors="replace")
        return text.splitlines()[-STDERR_TAIL_LINES:]

    def close(self):
        # partuv only exits once stdin closes, and open pipes run a many-piece model out of files
        try:
            self.process.stdin.close()
        except OSError:
            # stdin.close() raises on an exited engine but still closes stdin
            pass
        self.process.wait()
        self._stdout.close()
        remove_folder(self._log_dir)


def last_meaningful_line(tail):
    for line in reversed(tail):
        # tqdm and torch write carriage-return progress bars to stderr
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


class EngineOutput:
    def __init__(self, sink=None):
        self.sink = sink

    def feed(self, line):
        sink = self.sink
        if sink is None:
            return
        if line.startswith(PROGRESS_PREFIX):
            sink.progress_data.append(line.removeprefix(PROGRESS_PREFIX))
        elif line.startswith(SNAPSHOT_BEGIN):
            body = line.removeprefix(SNAPSHOT_BEGIN).removesuffix(SNAPSHOT_END)
            triangles_start = ("\n" + body).find("\nf ")
            if triangles_start == -1:
                triangles_start = len(body)
            uv_text = body[:triangles_start].replace("vt ", " ")
            triangle_text = body[triangles_start:].replace("f ", " ")
            uvs = numpy.fromstring(uv_text, dtype=numpy.float32, sep=" ")
            triangles = numpy.fromstring(triangle_text, dtype=numpy.int32, sep=" ")
            sink.uv_co = uvs.reshape(-1, 2)
            sink.uv_indices = triangles.reshape(-1, 3)
            sink.is_uv_data_ready = True


class BatchProcess:
    def __init__(self, args, env=None, sinks=None):
        self.args = args
        self.sinks = sinks or {}
        self.engine_process = EngineProcess(args, env)
        self.process = self.engine_process.process
        self._started = set()
        self._results = {}
        self._sent = None
        self._parser = EngineOutput()

    def started_stems(self):
        self.read_output()
        return self._started

    def read_output(self):
        parser = self._parser
        for line in self.engine_process.read_lines():
            if line.startswith(START_PREFIX):
                stem = line.removeprefix(START_PREFIX).strip()
                self._started.add(stem)
                parser.sink = self.sinks.get(stem)
            elif line.startswith(DONE_PREFIX):
                self._results[line.removeprefix(DONE_PREFIX).strip()] = 0
                parser.sink = None
            elif line.startswith(FAILED_PREFIX):
                stem, _, code = line.removeprefix(FAILED_PREFIX).strip().rpartition(" ")
                self._results[stem] = int(code)
                parser.sink = None
            else:
                parser.feed(line)

    def send(self, path, sink):
        self.sinks[path.stem] = sink
        self._sent = path.stem
        try:
            print(f"unwrap {path}", file=self.process.stdin, flush=True)
        except OSError:
            # writes to an exited engine fail
            pass

    def is_idle(self):
        if self.process.poll() is not None:
            return False
        self.read_output()
        return self._sent is None or self._sent in self._results

    def close(self):
        self.engine_process.close()

    def should_retry(self, stem):
        exited = self.process.poll() is not None
        started = self.started_stems()
        return (
            exited
            and stem not in started
            and stem not in self._results
            # without len(started) a startup crash is requeued forever
            and len(started) > 0
        )

    def poll_result(self, stem):
        # polling after the read drops the last markers of a process that just exited
        exit_code = self.process.poll()
        self.read_output()
        code = self._results.get(stem)
        if code is not None:
            return code
        if exit_code is None:
            return None
        return exit_code if exit_code != 0 else 1
