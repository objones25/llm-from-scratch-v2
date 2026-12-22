"""Run a command on a pseudo-terminal and type TEXT when it asks "... to continue: ".

    python run_in_pty.py TEXT COMMAND [ARGS...]

Prints everything the command wrote and exits with its status. A person types at a terminal; this is how
tests/launch.bats does the same without one, so the launcher's terminal check passes for the same reason.
"""

import os
import pty
import select
import sys
import time

PROMPT = b"to continue: "
TIMEOUT_S = 60


def main() -> int:
    text, command = sys.argv[1], sys.argv[2:]
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(command[0], command)  # noqa: S606 (the test runs the command it was given)
    output = b""
    typed = False
    deadline = time.monotonic() + TIMEOUT_S
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], 1.0)
        if not ready:
            continue
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        output += chunk
        if not typed and output.endswith(PROMPT):
            os.write(fd, text.encode() + b"\n")
            typed = True
    else:
        os.kill(pid, 9)
    _, status = os.waitpid(pid, 0)
    sys.stdout.write(output.decode(errors="replace").replace("\r\n", "\n"))
    return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    sys.exit(main())
