"""A persistent subprocess with per-request timeouts and isolated trace output."""
import json
import select
import subprocess


class WorkerProcess:
    def __init__(self, command, *, cwd, startup_timeout):
        self.command, self.cwd, self.startup_timeout = command, cwd, startup_timeout
        self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def start(self):
        if self.process is not None:
            return
        self.process = subprocess.Popen(self.command, cwd=self.cwd, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            if self.receive(self.startup_timeout).get('status') != 'ready':
                raise RuntimeError('Worker initialization failed')
        except Exception:
            self.close()
            raise

    def receive(self, timeout):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            self.close(force=True)
            raise TimeoutError('Worker timeout')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Worker exited without a response')
        response = json.loads(line)
        if not isinstance(response, dict) or response.get('status') == 'failed':
            raise RuntimeError('Worker operation failed')
        return response

    def call(self, message, *, timeout):
        try:
            self.process.stdin.write(json.dumps(message, ensure_ascii=False) + '\n')
            self.process.stdin.flush()
            return self.receive(timeout)
        except (OSError, ValueError, RuntimeError):
            self.close(force=True)
            raise

    def close(self, *, force=False):
        process, self.process = self.process, None
        if process is None:
            return
        try:
            if force:
                process.terminate()
            process.stdin.close()
            process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            process.stdout.close()
