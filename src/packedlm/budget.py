"""Spend and time-limit arithmetic for the launcher, plus the readers for what RunPod and the pod send back.

Standard library only: ``scripts/launch.sh`` runs it before any dependency is installed.

    python -m packedlm.budget COMMAND ...      (``scripts/launch.sh`` and ``scripts/pod_entry.sh`` are the callers)

The cap is a total over the whole project. A pod's money is committed when it launches, at the most it can
cost, and stays committed until RunPod's billing shows the pod's last possible second. RunPod billing lags, so
without that a pod that just ended would look free and the same money could be spent twice.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

__all__ = [
    "OLD_RUN_TOKENS_PER_S",
    "BudgetError",
    "Launch",
    "NoHoursLeft",
    "ResumeCheck",
    "SmokeTiming",
    "adopt",
    "allowed_hours",
    "billing_total",
    "check_resume",
    "committed_spend",
    "curl_config",
    "exited_pod_ids",
    "find_volume",
    "finished_stages",
    "live_pod_ids",
    "main",
    "missing_secrets",
    "pod_body",
    "project_cost",
    "read_launches",
    "reconcile",
    "smoke_timing",
    "step_losses",
]

PRETRAIN_STEPS = 18_500  # PRETRAIN_CONFIG.steps; repeated here because importing packedlm.optim needs torch
TOKENS_PER_STEP = 8 * 32 * 2_048  # micro_batches * rows_per_micro_batch * seq_len
OLD_RUN_PRETRAIN_HOURS = 87.9  # the design's estimate at the old run's measured 79.3 TFLOP/s
OLD_RUN_SFT_HOURS = 9.3
OLD_RUN_TOKENS_PER_S = PRETRAIN_STEPS * TOKENS_PER_STEP / (OLD_RUN_PRETRAIN_HOURS * 3600)

RUNPOD_API_PREFIX = "https://api.runpod.io/"
_METHODS = frozenset({"GET", "POST", "PATCH", "DELETE"})
_KEY = re.compile(r"[A-Za-z0-9_.\-]+")
_FINISHED_POD_STATUSES = frozenset({"EXITED", "TERMINATED"})
_CURL_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}


class BudgetError(Exception):
    """An operating error: bad input, or an answer from RunPod or a log that cannot be trusted."""


class NoHoursLeft(BudgetError):
    """The cap leaves less than one minute of the machine."""


@dataclass(frozen=True)
class Launch:
    """One pod launch. ``ended_at`` is when the launcher saw the pod end; ``None`` while it may still run."""

    pod_id: str
    started_at: datetime
    deadline_at: datetime
    max_cost_usd: float
    ended_at: datetime | None = None

    def last_possible_second(self) -> datetime:
        return self.deadline_at if self.ended_at is None else min(self.ended_at, self.deadline_at)


def committed_spend(billed_usd: float, launches: Sequence[Launch], billing_as_of: datetime) -> float:
    """Dollars already spent or possibly about to be: billed, plus the maximum cost of every launch that billing
    has not yet seen to the end. A launch counts once billing reaches its last possible second; before that it is
    counted in full on top of whatever part of it is billed, which can overstate and never understates."""
    if not math.isfinite(billed_usd) or billed_usd < 0:
        raise BudgetError(f"billed amount must be a finite number of at least 0, got {billed_usd}")
    if billing_as_of.tzinfo is None:
        raise BudgetError("the billing time has no timezone")
    unbilled = sum(x.max_cost_usd for x in launches if x.last_possible_second() > billing_as_of)
    return billed_usd + unbilled


def allowed_hours(cap_usd: float, committed_usd: float, price_usd_per_hour: float, stage_limit_hours: float) -> float:
    """Hours a new pod may run: the stage's limit, or what the cap leaves, whichever is less, in whole minutes
    rounded down. Raises ``NoHoursLeft`` below one minute."""
    if not math.isfinite(cap_usd) or cap_usd <= 0:
        raise BudgetError(f"cap must be a finite number above 0, got {cap_usd}")
    if not math.isfinite(committed_usd) or committed_usd < 0:
        raise BudgetError(f"committed spend must be a finite number of at least 0, got {committed_usd}")
    if not math.isfinite(price_usd_per_hour) or price_usd_per_hour <= 0:
        raise BudgetError(f"price must be a finite number above 0, got {price_usd_per_hour}")
    if not math.isfinite(stage_limit_hours) or stage_limit_hours <= 0:
        raise BudgetError(f"stage limit must be a finite number above 0, got {stage_limit_hours}")
    remaining = max(cap_usd - committed_usd, 0.0)
    minutes = math.floor(min(stage_limit_hours, remaining / price_usd_per_hour) * 60)
    # Rounding can leave the last whole minute a hair over the cap (cap 240.91, committed 140.25, price 0.30 does).
    if minutes > 0 and committed_usd + (minutes / 60) * price_usd_per_hour > cap_usd:
        minutes -= 1
    if minutes < 1:
        raise NoHoursLeft(f"no hours left: cap {cap_usd:.2f}, committed {committed_usd:.2f}")
    return minutes / 60


# --- what RunPod answers -----------------------------------------------------------------------------------------


def _as_dict(value: object) -> Mapping[str, Any] | None:
    return cast("Mapping[str, Any]", value) if isinstance(value, dict) else None


def _as_list(value: object) -> list[Any] | None:
    return cast("list[Any]", value) if isinstance(value, list) else None


def _load(text: str, what: str) -> Mapping[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise BudgetError(f"{what} is not JSON: {error}") from error
    body = _as_dict(value)
    if body is None:
        raise BudgetError(f"{what} is not a JSON object")
    return body


def _amount(record: Mapping[str, Any], key: str, what: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise BudgetError(f"{what} has no usable {key}")
    return float(value)


def _bucket_time(record: Mapping[str, Any], key: str) -> datetime:
    value = record.get(key)
    if not isinstance(value, str):
        raise BudgetError(f"a billing record has no {key}")
    return _instant(value)


def billing_total(text: str, *, since: datetime) -> float:
    """Dollars in a ``GET /v2/billing/pods`` or ``/network-volumes`` answer, summed over its day buckets.

    RunPod snaps ``startTime`` and ``endTime`` to the edges of ``bucketSize`` buckets (OpenAPI document, list billing
    parameters), so a month bucket takes in spend from before the project. Every record must therefore be a bucket of
    at most one day that starts at or after ``since``; anything else is refused, not counted. The answer's own totals
    must equal the sum of its records, which catches a cut-off answer.
    """
    if since.tzinfo is None:
        raise BudgetError("the billing start has no timezone")
    body = _load(text, "billing answer")
    _check_one_page(body, "billing answer")
    records = _as_list(body.get("records"))
    if records is None:
        raise BudgetError("billing answer has no records list")
    total = 0.0
    for raw in records:
        record = _as_dict(raw)
        if record is None:
            raise BudgetError("billing answer has a record that is not an object")
        start, end = _bucket_time(record, "startTime"), _bucket_time(record, "endTime")
        if start < since:
            raise BudgetError(
                f"billing bucket {start.isoformat()} starts before the project start {since.isoformat()}: "
                "it includes spend from before the project, so it is not counted"
            )
        if end - start > timedelta(days=1):
            raise BudgetError(f"billing bucket {start.isoformat()} to {end.isoformat()} is not a day bucket")
        total += _amount(record, "totalAmount", "a billing record")
    metadata = _as_dict(body.get("metadata"))
    totals = _as_dict(metadata.get("totals")) if metadata else None
    if totals is None:
        raise BudgetError("billing answer has no usable metadata.totals.totalAmount")
    stated = _amount(totals, "totalAmount", "billing metadata.totals")
    if abs(stated - total) > max(0.01, 1e-4 * total):
        raise BudgetError(f"billing totals say ${stated:.2f} but the records add up to ${total:.2f}: partial answer")
    return total


def _check_one_page(body: Mapping[str, Any], what: str) -> None:
    pagination = _as_dict(body.get("pagination"))
    if pagination and pagination.get("hasNextPage"):
        raise BudgetError(f"{what} has more than one page; this launcher reads only the first")


def _pods(text: str) -> list[Mapping[str, Any]]:
    body = _load(text, "pod list")
    pods = _as_list(body.get("pods"))
    if pods is None:
        raise BudgetError("pod list has no 'pods' array")
    _check_one_page(body, "pod list")
    result: list[Mapping[str, Any]] = []
    for raw in pods:
        pod = _as_dict(raw)
        if pod is None or not isinstance(pod.get("id"), str) or not isinstance(pod.get("name"), str):
            raise BudgetError("pod list has an entry without an id and a name")
        if not isinstance(pod.get("status"), str):
            raise BudgetError(f"pod {pod['id']} has no status")
        result.append(pod)
    return result


def live_pod_ids(text: str, name_prefix: str) -> list[str]:
    """Ids of this project's pods (by name prefix) that are not EXITED or TERMINATED."""
    return [
        str(p["id"])
        for p in _pods(text)
        if str(p["name"]).startswith(name_prefix) and p["status"] not in _FINISHED_POD_STATUSES
    ]


def pod_name(text: str, pod_id: str) -> str:
    """The name of the pod ``pod_id`` in a ``GET /v2/pods`` answer."""
    body = _load(text, "pod list")
    pods = _as_list(body.get("pods"))
    if pods is None:
        raise BudgetError("pod list has no 'pods' array")
    names = [p.get("name") for p in map(_as_dict, pods) if p is not None and p.get("id") == pod_id]
    if len(names) != 1 or not isinstance(names[0], str):
        raise BudgetError(f"pod list has no single named pod {pod_id}")
    return names[0]


def find_volume(text: str, name: str) -> tuple[str, str] | None:
    """``(id, dataCenter)`` of the network volume called ``name``, or ``None``."""
    body = _load(text, "volume list")
    volumes = _as_list(body.get("networkVolumes"))
    if volumes is None:
        raise BudgetError("volume list has no 'networkVolumes' array")
    _check_one_page(body, "volume list")
    found = [v for v in map(_as_dict, volumes) if v is not None and v.get("name") == name]
    if len(found) > 1:
        raise BudgetError(f"more than one volume is called {name}")
    if not found:
        return None
    volume_id, data_center = found[0].get("id"), found[0].get("dataCenter")
    if not isinstance(volume_id, str) or not isinstance(data_center, str):
        raise BudgetError(f"volume {name} has no id or data center")
    return volume_id, data_center


# --- the launch record (.launches.jsonl) -------------------------------------------------------------------------


def _events(lines: Sequence[str]) -> list[Mapping[str, Any]]:
    events: list[Mapping[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise BudgetError(f"launch record line {number} is not JSON: {error}") from error
        record = _as_dict(event)
        if record is None or not isinstance(record.get("event"), str):
            raise BudgetError(f"launch record line {number} has no event")
        events.append(record)
    return events


def _moment(event: Mapping[str, Any], key: str) -> datetime:
    value = event.get(key)
    if not isinstance(value, str):
        raise BudgetError(f"launch record {event.get('event')} has no {key}")
    try:
        moment = datetime.fromisoformat(value)
    except ValueError as error:
        raise BudgetError(f"launch record {event.get('event')} has an invalid {key}: {value!r}") from error
    if moment.tzinfo is None:
        raise BudgetError(f"launch record {event.get('event')} has a {key} without a timezone")
    return moment


def _launch_from(event: Mapping[str, Any], pod_id: str) -> Launch:
    cost = event.get("max_cost_usd")
    if isinstance(cost, bool) or not isinstance(cost, int | float):
        raise BudgetError(f"launch record {event.get('event')} has no max_cost_usd")
    return Launch(pod_id, _moment(event, "started_at"), _moment(event, "deadline_at"), float(cost), None)


PROVISIONAL = "intent:"  # pod id of a launch that was written down before RunPod answered


def _intent_id(event: Mapping[str, Any]) -> str:
    intent_id = event.get("intent_id")
    if not isinstance(intent_id, str) or not intent_id:
        raise BudgetError(f"launch record {event.get('event')} has no intent_id")
    return intent_id


def read_launches(lines: Sequence[str]) -> list[Launch]:
    """The launches in the record. An ``intent`` line is written before the pod is requested and counts at its
    maximum cost until a ``launch`` line names it (``intent_id``) or an ``intent_void`` line says no pod was made."""
    launches: dict[str, Launch] = {}
    for event in _events(lines):
        kind = event["event"]
        pod_id = event.get("pod_id")
        if kind == "intent":
            intent_id = _intent_id(event)
            launches[PROVISIONAL + intent_id] = _launch_from(event, PROVISIONAL + intent_id)
        elif kind == "intent_void":
            if launches.pop(PROVISIONAL + _intent_id(event), None) is None:
                raise BudgetError(f"intent_void for an unknown intent {event.get('intent_id')}")
        elif kind == "launch":
            if not isinstance(pod_id, str):
                raise BudgetError("launch record has no pod_id")
            if "intent_id" in event:
                launches.pop(PROVISIONAL + _intent_id(event), None)
            launches[pod_id] = _launch_from(event, pod_id)
        elif kind == "outcome":
            if not isinstance(pod_id, str) or pod_id not in launches:
                raise BudgetError(f"outcome for an unknown pod {pod_id}")
            old = launches[pod_id]
            launches[pod_id] = Launch(pod_id, old.started_at, old.deadline_at, old.max_cost_usd, _moment(event, "at"))
    return list(launches.values())


def adopt(lines: Sequence[str], pods_text: str, name_prefix: str) -> list[dict[str, Any]]:
    """``launch`` events for pods RunPod lists under a stage's name that the record has no pod id for, one per
    waiting intent of that stage (oldest first). This is how a pod created by a request whose answer was lost
    gets its record."""
    events = _events(lines)
    known = {str(e["pod_id"]) for e in events if e["event"] == "launch"}
    provisional = {x.pod_id for x in read_launches(lines) if x.pod_id.startswith(PROVISIONAL)}
    still_waiting = {
        PROVISIONAL + _intent_id(e): e
        for e in events
        if e["event"] == "intent" and PROVISIONAL + _intent_id(e) in provisional
    }
    adopted: list[dict[str, Any]] = []
    for pod in _pods(pods_text):
        pod_id, name = str(pod["id"]), str(pod["name"])
        if pod_id in known or pod["status"] == "TERMINATED" or not name.startswith(name_prefix):
            continue
        stage = name.removeprefix(name_prefix)
        for key, intent in still_waiting.items():
            if intent.get("stage") == stage:
                adopted.append({**intent, "event": "launch", "pod_id": pod_id})
                del still_waiting[key]
                break
    return adopted


def finished_stages(lines: Sequence[str]) -> set[str]:
    """Stages with a launch whose pod was seen EXITED (the pod stops itself when the stage completes)."""
    events = _events(lines)
    stage_of = {str(e["pod_id"]): str(e.get("stage")) for e in events if e["event"] == "launch"}
    return {
        stage_of[str(e["pod_id"])]
        for e in events
        if e["event"] == "outcome" and e.get("outcome") == "finished" and str(e["pod_id"]) in stage_of
    }


def _exited_cleanly(pod: Mapping[str, Any]) -> bool:
    """``restarts.lastExitCode`` is documented as the container's most recent exit code
    (https://api.runpod.io/v2/openapi.json, schema PodRestarts). Only the integer 0 counts: a missing, null or
    non-integer value is not success."""
    restarts = _as_dict(pod.get("restarts"))
    code = restarts.get("lastExitCode") if restarts else None
    return isinstance(code, int) and not isinstance(code, bool) and code == 0


def reconcile(lines: Sequence[str], pods_text: str) -> list[tuple[str, str]]:
    """``(pod_id, outcome)`` for each launch with no outcome yet whose pod has stopped. An EXITED pod whose last
    exit code is 0 is ``finished``; any other EXITED pod is ``stopped`` (it may have run out of time or crashed,
    and the stage can be run again); a pod missing from the list or TERMINATED is ``gone``. A pod that is still
    provisional (no pod id yet) is left alone."""
    pods = {str(p["id"]): p for p in _pods(pods_text)}
    seen = {str(e["pod_id"]) for e in _events(lines) if e["event"] == "outcome"}
    result: list[tuple[str, str]] = []
    for launch in read_launches(lines):
        if launch.pod_id in seen or launch.pod_id.startswith(PROVISIONAL):
            continue
        pod = pods.get(launch.pod_id)
        if pod is not None and pod["status"] == "EXITED":
            result.append((launch.pod_id, "finished" if _exited_cleanly(pod) else "stopped"))
        elif pod is None or pod["status"] == "TERMINATED":
            result.append((launch.pod_id, "gone"))
    return result


def exited_pod_ids(text: str, name_prefix: str) -> list[str]:
    """Ids of this project's EXITED pods. They cost money while they exist, so the launcher deletes every one it
    sees, on every run, until the delete works."""
    return [str(p["id"]) for p in _pods(text) if str(p["name"]).startswith(name_prefix) and p["status"] == "EXITED"]


def missing_secrets(text: str, names: Sequence[str]) -> list[str]:
    """The names in ``names`` that a ``GET /v2/account/secrets`` answer does not list (names compare ignoring
    case, as RunPod does). Values are never part of the answer."""
    body = _load(text, "secret list")
    secrets = _as_list(body.get("secrets"))
    if secrets is None:
        raise BudgetError("secret list has no 'secrets' array")
    have: set[str] = set()
    for raw in secrets:
        secret = _as_dict(raw)
        name = secret.get("name") if secret else None
        if not isinstance(name, str):
            raise BudgetError("secret list has an entry without a name")
        have.add(name.lower())
    return [name for name in names if name.lower() not in have]


# --- curl ---------------------------------------------------------------------------------------------------------


def _curl_quote(text: str) -> str:
    out: list[str] = []
    for char in text:
        if char in _CURL_ESCAPES:
            out.append(_CURL_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            raise BudgetError("the body has a control character curl's config cannot carry")
        else:
            out.append(char)
    return "".join(out)


def curl_config(method: str, url: str, key: str, body: str | None) -> str:
    """A curl config file (for ``curl --config -``) so the API key and the body travel on standard input and
    never appear in the process list."""
    if method not in _METHODS:
        raise BudgetError(f"method {method} is not one of {sorted(_METHODS)}")
    if not url.startswith(RUNPOD_API_PREFIX) or any(c in url for c in '"\\\n \r'):
        raise BudgetError(f"url must start with {RUNPOD_API_PREFIX}")
    if not _KEY.fullmatch(key):
        raise BudgetError("the API key is empty or has characters a key never has")
    lines = [
        f'url = "{url}"',
        f'request = "{method}"',
        f'header = "Authorization: Bearer {key}"',
        'header = "Content-Type: application/json"',
    ]
    if body is not None:
        lines.append(f'data = "{_curl_quote(body)}"')
    return "\n".join(lines) + "\n"


# --- the pod request ----------------------------------------------------------------------------------------------

# The GPUs a stage may run on, by the name PACKEDLM_GPU takes: RunPod's id and its Secure Cloud price per hour
# (get-capacity, 2026-12-22). The plan used the A100; the H100 SXM was added when no A100 was free.
GPU_OPTIONS: dict[str, tuple[str, float]] = {
    "a100": ("NVIDIA A100-SXM4-80GB", 2.19),
    "h100": ("NVIDIA H100 80GB HBM3", 4.39),
}
MIN_CUDA_VERSION = "13.0"  # the locked torch wheels bring CUDA 13 libraries, which need a driver for 13
CPU_ID, CPU_VCPUS = "cpu5c", 16
# The CPU flavors and sizes prepare may run on, in the order launch.sh tries them when RunPod has no capacity for one
# (a create request names a single flavor and size). The price check still applies to each.
CPU_OPTIONS: tuple[tuple[str, int], ...] = (
    ("cpu5c", 16),
    ("cpu5c", 8),
    ("cpu5g", 16),
    ("cpu5g", 8),
    ("cpu3c", 16),
    ("cpu3c", 8),
)
CONTAINER_DISK_GB = 30
VOLUME_MOUNT = "/workspace"
_IMAGE_WITH_DIGEST = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")


def pod_body(
    *,
    name: str,
    image: str,
    machine: str,
    volume_id: str,
    data_center: str,
    stop_at: str,
    env: Mapping[str, str],
    start_command: str,
    cpu: tuple[str, int] | None = None,
    gpu: str | None = None,
) -> str:
    """The ``POST /v2/pods`` body. It always has a ``stopAt`` (RunPod stops the pod then, whatever the pod is
    doing) and never restarts the container: the supervisor inside the pod owns restarts."""
    if _IMAGE_WITH_DIGEST.fullmatch(image) is None:
        raise BudgetError(f"image must be pinned by a full sha256 digest, got {image!r}")
    try:
        stops = datetime.fromisoformat(stop_at)
    except ValueError as error:
        raise BudgetError(f"stop_at is not a time: {stop_at!r}") from error
    if stops.tzinfo is None:
        raise BudgetError(f"stop_at has no timezone: {stop_at!r}")
    if machine not in ("gpu", "cpu"):
        raise BudgetError(f"machine must be gpu or cpu, got {machine!r}")
    if gpu is not None and machine != "gpu":
        raise BudgetError(f"a gpu choice is only for gpu pods, got {gpu!r} for a {machine} pod")
    gpu_name = "a100" if gpu is None else gpu
    if gpu_name not in GPU_OPTIONS:
        raise BudgetError(f"gpu must be one of {', '.join(GPU_OPTIONS)}, got {gpu_name!r}")
    if cpu is not None and machine != "cpu":
        raise BudgetError(f"a cpu choice is only for cpu pods, got {cpu!r} for a {machine} pod")
    cpu_id, cpu_vcpus = (CPU_ID, CPU_VCPUS) if cpu is None else cpu
    if (cpu_id, cpu_vcpus) not in CPU_OPTIONS:
        raise BudgetError(f"cpu choice {cpu_id}:{cpu_vcpus} is not in CPU_OPTIONS")
    compute: dict[str, Any] = (
        {"gpu": {"id": GPU_OPTIONS[gpu_name][0], "count": 1, "minCudaVersion": MIN_CUDA_VERSION}}
        if machine == "gpu"
        else {"cpu": {"id": cpu_id, "vcpuCount": cpu_vcpus}}
    )
    body: dict[str, Any] = {
        "name": name,
        "cloud": "SECURE",
        "dataCenterIds": [data_center],
        "image": image,
        "disk": CONTAINER_DISK_GB,
        "mounts": {"network": [{"volumeId": volume_id, "path": VOLUME_MOUNT}]},
        "env": dict(env),
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [start_command],
        "stopAt": stop_at,
        "restarts": {"policy": "NEVER"},
        **compute,
    }
    return json.dumps(body, sort_keys=True)


# --- smoke --------------------------------------------------------------------------------------------------------


def _step_records(lines: Sequence[str], message: str = "step") -> list[Mapping[str, Any]]:
    """The JSON lines that say ``"message": "step"`` (or another ``message``). A log cut by ``kill -9`` can end
    in half a line, so only the last line may fail to parse; a bad line anywhere else is an error."""
    records: list[Mapping[str, Any]] = []
    last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            if index == last:  # nsp: ignore NSP007 a torn last line is what SIGKILL leaves; see the docstring
                continue  # obs: allow LOG007 (the same torn tail)
            raise BudgetError(f"log line {index + 1} is not JSON: {error}") from error
        step = _as_dict(record)
        if step is not None and step.get("message") == message:
            records.append(step)
    return records


def _number(record: Mapping[str, Any], key: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BudgetError(f"a step record has no numeric {key}: {record}")
    return float(value)


def step_losses(lines: Sequence[str], *, first: int, last: int) -> dict[int, float]:
    """Loss per step for steps ``first..last``; a step missing from the range is an error."""
    losses: dict[int, float] = {}
    for record in _step_records(lines):
        step = int(_number(record, "step"))
        if first <= step <= last:
            loss = _number(record, "loss")
            if step in losses and losses[step] != loss:
                raise BudgetError(f"step {step} is logged twice with different losses")
            losses[step] = loss
    for step in range(first, last + 1):
        if step not in losses:
            raise BudgetError(f"step {step} is missing from the log")
    return losses


RESUME_FIRST_STEP_REL_TOL = 1e-5  # the first resumed step runs the same kernels on the same state
RESUME_LATER_ABS_TOL = 0.01  # CUDA's SDPA backward is not deterministic, so later steps drift in the last bits
EVALS_PER_PRETRAIN = PRETRAIN_STEPS // 500  # validation and sampling run every 500 steps


@dataclass(frozen=True)
class ResumeCheck:
    """How far the resumed run's losses were from the first run's: relative at the first step, absolute after."""

    first_step_rel_diff: float
    max_abs_diff: float


def check_resume(first_attempt: Sequence[str], second_attempt: Sequence[str], *, first: int, last: int) -> ResumeCheck:
    """The resumed run must continue from the checkpoint (its first record is step ``first``, none below it), the
    loss at step ``first`` must agree within ``RESUME_FIRST_STEP_REL_TOL`` of the first run's, and steps after
    it within ``RESUME_LATER_ABS_TOL``. Exact equality is only a CPU property (ruling R34). Returns the differences."""
    steps = [int(_number(r, "step")) for r in _step_records(second_attempt)]
    if not steps or steps[0] != first:
        raise BudgetError(
            f"the resumed run's first step record is {steps[0] if steps else 'missing'}, not {first}: "
            "it did not continue from the checkpoint"
        )
    if min(steps) < first:
        raise BudgetError(f"the resumed run logged a step below step {first}: it did not continue from the checkpoint")
    before = step_losses(first_attempt, first=first, last=last)
    after = step_losses(second_attempt, first=first, last=last)
    if before[first] == 0 or not math.isfinite(before[first]):
        raise BudgetError(f"step {first}: the first run's loss {before[first]!r} cannot be compared by relative error")
    first_rel = abs(after[first] - before[first]) / abs(before[first])
    if not first_rel <= RESUME_FIRST_STEP_REL_TOL:
        raise BudgetError(
            f"step {first}: loss {before[first]!r} before the kill, {after[first]!r} after the resume "
            f"(relative difference {first_rel:.2e}, limit {RESUME_FIRST_STEP_REL_TOL:.0e})"
        )
    max_abs = 0.0
    for step in range(first + 1, last + 1):
        diff = abs(after[step] - before[step])
        if not diff <= RESUME_LATER_ABS_TOL:  # also true for NaN
            raise BudgetError(
                f"step {step}: loss {before[step]!r} before the kill, {after[step]!r} after the resume "
                f"(difference {diff:.3g}, limit {RESUME_LATER_ABS_TOL})"
            )
        max_abs = max(max_abs, diff)
    return ResumeCheck(first_step_rel_diff=first_rel, max_abs_diff=max_abs)


@dataclass(frozen=True)
class SmokeTiming:
    """Training speed with its checkpoint saves, and what one validation-plus-sampling costs (ruling R37)."""

    tokens_per_s: float
    eval_s_per_event: float


def _stamp(records: Sequence[Mapping[str, Any]], step: int) -> datetime:
    for record in records:
        if int(_number(record, "step")) == step:
            text = record.get("timestamp")
            if not isinstance(text, str):
                raise BudgetError(f"the record of step {step} has no timestamp")
            return _instant(text)
    raise BudgetError(f"step {step} is missing from the log")


def smoke_timing(lines: Sequence[str], *, first: int, last: int, tokens_per_step: int = TOKENS_PER_STEP) -> SmokeTiming:
    """Throughput over steps ``first+1..last`` from the step records' timestamps, so a checkpoint save inside the
    window slows it, as it will in the real run. The ``evaluation`` records (``validate_s`` and ``sample_s``) that
    fall inside the window are taken out of the elapsed time and reported per event instead, because the real run
    pays them every 500 steps, not every 100. At least one must be there: smoke has to run validation."""
    if not 0 < first < last:
        raise BudgetError(f"the timing window {first}..{last} is empty")
    steps = _step_records(lines)
    elapsed_s = (_stamp(steps, last) - _stamp(steps, first)).total_seconds()
    # An evaluation after step N is logged between the records of steps N and N+1.
    events = [e for e in _step_records(lines, "evaluation") if first <= int(_number(e, "step")) < last]
    if not events:
        raise BudgetError(f"no evaluation record for a step in {first}..{last - 1}: smoke did not run validation")
    costs = [_number(e, "validate_s") + _number(e, "sample_s") for e in events]
    train_s = elapsed_s - sum(costs)
    if train_s <= 0:
        raise BudgetError(f"steps {first + 1} to {last} took {elapsed_s:.1f} s, leaving no time left after evaluation")
    return SmokeTiming(
        tokens_per_s=(last - first) * tokens_per_step / train_s, eval_s_per_event=statistics.median(costs)
    )


def project_cost(
    tokens_per_s: float, committed_usd: float, price_usd_per_hour: float, eval_s_per_event: float = 0.0
) -> tuple[float, float, float]:
    """``(pretrain hours, SFT hours, total project dollars)`` if the rest of the project runs at ``tokens_per_s``.
    Pretraining adds ``eval_s_per_event`` for each of its validation-and-sampling rounds (every 500 steps).
    SFT scales the design's estimate by how much slower or faster this machine is than the old run."""
    if not math.isfinite(tokens_per_s) or tokens_per_s <= 0:
        raise BudgetError(f"throughput must be above 0, got {tokens_per_s}")
    if not math.isfinite(eval_s_per_event) or eval_s_per_event < 0:
        raise BudgetError(f"evaluation time must be a finite number of at least 0, got {eval_s_per_event}")
    pretrain_hours = (PRETRAIN_STEPS * TOKENS_PER_STEP / tokens_per_s + EVALS_PER_PRETRAIN * eval_s_per_event) / 3600
    sft_hours = OLD_RUN_SFT_HOURS * OLD_RUN_TOKENS_PER_S / tokens_per_s
    return pretrain_hours, sft_hours, committed_usd + (pretrain_hours + sft_hours) * price_usd_per_hour


# --- command line -------------------------------------------------------------------------------------------------

SMOKE_RESUME_STEPS = (101, 120)
SMOKE_TIMING_STEPS = (20, 120)  # timed from the record of step 20 to that of step 120: skips compilation, holds a save


def _text(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _lines(path: str) -> list[str]:
    return _text(path).splitlines()


def _launch_lines(path: str) -> list[str]:
    try:
        return _lines(path)
    except FileNotFoundError:
        return []  # no launch has been recorded yet


def _instant(text: str) -> datetime:
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise BudgetError(f"not a time: {text!r}") from error
    if moment.tzinfo is None:
        raise BudgetError(f"the time has no timezone: {text!r}")
    return moment


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m packedlm.budget")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, *flags: str) -> None:
        command = sub.add_parser(name)
        for flag in flags:
            command.add_argument(f"--{flag}", required=True)

    add("committed", "launches", "pod-billing", "volume-billing", "now", "lag-hours", "billing-since")
    add("allowed", "cap", "committed", "price", "limit-hours")
    add("live-pods", "pods", "prefix")
    add("pod-name", "pods", "id")
    add("find-volume", "volumes", "name")
    add("reconcile", "launches", "pods")
    add("adopt", "launches", "pods", "prefix")
    add("exited-pods", "pods", "prefix")
    add("intent-event", "intent-id", "stage", "started", "deadline", "max-cost", "price", "commit")
    add("void-event", "intent-id")
    add("to-epoch", "at")
    add("missing-secrets", "secrets", "names")
    add("finished", "launches", "stage")
    add("add-hours", "start", "hours")
    launch = sub.add_parser("launch-event")
    for flag in ("pod-id", "stage", "started", "deadline", "max-cost", "price", "commit"):
        launch.add_argument(f"--{flag}", required=True)
    launch.add_argument("--intent-id", default=None)
    add("outcome-event", "pod-id", "outcome", "at")
    add("smoke-event", "result", "gpu")
    add("smoke-check", "first-log", "second-log", "out")
    add("smoke-report", "result", "committed", "price", "limit")
    baseline = sub.add_parser("smoke-baseline")
    baseline.add_argument("--launches", required=True)
    baseline.add_argument("--gpu", help="refuse a smoke result measured on another GPU")
    add("gpu-price", "gpu")
    body = sub.add_parser("pod-body")
    for flag in ("name", "image", "machine", "volume-id", "data-center", "stop-at", "start-command"):
        body.add_argument(f"--{flag}", required=True)
    body.add_argument("--env", action="append", default=[], help="NAME=value, repeatable")
    body.add_argument("--cpu", help="ID:VCPUS from CPU_OPTIONS, for a cpu pod (default the first)")
    body.add_argument("--gpu", help="a name from GPU_OPTIONS, for a gpu pod (default a100)")
    sub.add_parser("cpu-options", help="the CPU fallback list, one ID:VCPUS per line")
    field = sub.add_parser("json-field")
    field.add_argument("path", help="dotted path into the JSON on standard input")
    secret = sub.add_parser("secret-body")
    secret.add_argument("--name", required=True)
    curl = sub.add_parser("curl-config")
    curl.add_argument("method")
    curl.add_argument("url")
    return parser


def _event_json(**fields: object) -> str:
    return json.dumps(fields, sort_keys=True)


def _smoke_report(args: argparse.Namespace) -> str:
    result = _load(_text(args.result), "smoke result")
    throughput = _number(result, "throughput_tokens_per_s")
    eval_s = _number(result, "eval_seconds_per_event")
    pretrain_hours, sft_hours, total = project_cost(throughput, float(args.committed), float(args.price), eval_s)
    limit = float(args.limit)
    report = (
        f"smoke throughput: {throughput:,.0f} tokens/s, validation and sampling {eval_s:.1f} s per 500 steps\n"
        f"projected pretraining: {pretrain_hours:.1f} h, SFT: {sft_hours:.1f} h\n"
        f"projected total project cost: ${total:.2f} against a limit of ${limit:.2f}"
    )
    if total > limit:
        raise BudgetError(f"{report}\nOVER the limit: stop and decide before pretraining")
    return report


def _smoke_check(args: argparse.Namespace) -> str:
    first_log, second_log = _lines(args.first_log), _lines(args.second_log)
    resume = check_resume(first_log, second_log, first=SMOKE_RESUME_STEPS[0], last=SMOKE_RESUME_STEPS[1])
    timing = smoke_timing(first_log, first=SMOKE_TIMING_STEPS[0], last=SMOKE_TIMING_STEPS[1])
    text = _event_json(
        throughput_tokens_per_s=timing.tokens_per_s,
        eval_seconds_per_event=timing.eval_s_per_event,
        resume_losses_match=True,
        resume_step_101_rel_diff=resume.first_step_rel_diff,
        resume_max_abs_diff_102_120=resume.max_abs_diff,
    )
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return text


def _smoke_baseline(args: argparse.Namespace) -> str:
    """The latest smoke throughput, refused unless it was measured on ``args.gpu``: the cost projection and the
    throughput alert only hold on the GPU they were measured on."""
    for event in reversed(_events(_launch_lines(args.launches))):
        if event["event"] == "smoke":
            measured_on = event.get("gpu")
            if args.gpu is not None and measured_on != args.gpu:
                raise BudgetError(
                    f"the latest smoke result was measured on {measured_on}, not {args.gpu}; "
                    f"run `launch.sh smoke` with PACKEDLM_GPU={args.gpu} first"
                )
            return str(event["throughput_tokens_per_s"])
    raise BudgetError("no smoke result is recorded; run `launch.sh smoke` first")


def _curl_config_from_stdin(args: argparse.Namespace) -> str:
    key, _, body = sys.stdin.read().partition("\n")
    return curl_config(args.method, args.url, key, body or None).rstrip("\n")


def _run(args: argparse.Namespace) -> str:  # nsp: ignore NSP001 dispatch on the command name
    command: str = args.command
    if command == "committed":
        since = _instant(args.billing_since)
        billed = billing_total(_text(args.pod_billing), since=since) + billing_total(
            _text(args.volume_billing), since=since
        )
        if billed > 0 and not Path(args.launches).exists():
            raise BudgetError(
                f"no launch record at {args.launches}, but billing shows ${billed:.2f} spent: "
                "restore the file, or the cap cannot be checked"
            )
        as_of = datetime.fromisoformat(args.now) - timedelta(hours=float(args.lag_hours))
        total = committed_spend(billed, read_launches(_launch_lines(args.launches)), as_of)
        return f"{math.ceil(round(total * 100, 6)) / 100:.2f}"
    if command == "allowed":
        hours = allowed_hours(float(args.cap), float(args.committed), float(args.price), float(args.limit_hours))
        cost = math.ceil(hours * float(args.price) * 100) / 100
        return f"{hours:.4f} {cost:.2f} {round(hours * 3600)}"
    if command == "live-pods":
        return "\n".join(live_pod_ids(_text(args.pods), args.prefix))
    if command == "pod-name":
        return pod_name(_text(args.pods), args.id)
    if command == "find-volume":
        found = find_volume(_text(args.volumes), args.name)
        return "" if found is None else f"{found[0]} {found[1]}"
    if command == "reconcile":
        pairs = reconcile(_launch_lines(args.launches), _text(args.pods))
        return "\n".join(f"{pod} {outcome}" for pod, outcome in pairs)
    if command == "adopt":
        return "\n".join(
            json.dumps(e, sort_keys=True) for e in adopt(_launch_lines(args.launches), _text(args.pods), args.prefix)
        )
    if command == "exited-pods":
        return "\n".join(exited_pod_ids(_text(args.pods), args.prefix))
    if command == "intent-event":
        return _event_json(
            event="intent",
            intent_id=args.intent_id,
            stage=args.stage,
            started_at=args.started,
            deadline_at=args.deadline,
            max_cost_usd=float(args.max_cost),
            price_usd_per_hour=float(args.price),
            commit=args.commit,
        )
    if command == "void-event":
        return _event_json(event="intent_void", intent_id=args.intent_id)
    if command == "to-epoch":
        return str(int(_instant(args.at).timestamp()))
    if command == "missing-secrets":
        return "\n".join(missing_secrets(_text(args.secrets), args.names.split(",")))
    if command == "finished":
        return "yes" if args.stage in finished_stages(_launch_lines(args.launches)) else "no"
    if command == "add-hours":
        return _iso(datetime.fromisoformat(args.start) + timedelta(hours=float(args.hours)))
    if command == "launch-event":
        return _event_json(
            event="launch",
            **({"intent_id": args.intent_id} if args.intent_id else {}),
            pod_id=args.pod_id,
            stage=args.stage,
            started_at=args.started,
            deadline_at=args.deadline,
            max_cost_usd=float(args.max_cost),
            price_usd_per_hour=float(args.price),
            commit=args.commit,
        )
    if command == "outcome-event":
        return _event_json(event="outcome", pod_id=args.pod_id, outcome=args.outcome, at=args.at)
    if command == "smoke-event":
        result = _load(_text(args.result), "smoke result")
        if args.gpu not in GPU_OPTIONS:
            raise BudgetError(f"gpu must be one of {', '.join(GPU_OPTIONS)}, got {args.gpu!r}")
        return _event_json(
            event="smoke", gpu=args.gpu, throughput_tokens_per_s=_number(result, "throughput_tokens_per_s")
        )
    if command == "smoke-check":
        return _smoke_check(args)
    if command == "smoke-report":
        return _smoke_report(args)
    if command == "smoke-baseline":
        return _smoke_baseline(args)
    if command == "gpu-price":
        if args.gpu not in GPU_OPTIONS:
            raise BudgetError(f"gpu must be one of {', '.join(GPU_OPTIONS)}, got {args.gpu!r}")
        return f"{GPU_OPTIONS[args.gpu][1]:.2f}"
    if command == "curl-config":
        return _curl_config_from_stdin(args)
    if command == "json-field":
        node: Any = _load(sys.stdin.read(), "answer")
        for part in args.path.split("."):
            child = _as_dict(node)
            if child is None or part not in child:
                raise BudgetError(f"the answer has no field {args.path}")
            node = child[part]
        return str(node)
    if command == "secret-body":
        value = sys.stdin.read().removesuffix("\n")
        if not value:
            raise BudgetError(f"the value for secret {args.name} is empty")
        return json.dumps({"name": args.name, "value": value})
    if command == "pod-body":
        env = dict(item.split("=", 1) for item in args.env)
        return pod_body(
            name=args.name,
            image=args.image,
            machine=args.machine,
            volume_id=args.volume_id,
            data_center=args.data_center,
            stop_at=args.stop_at,
            env=env,
            start_command=args.start_command,
            cpu=_cpu_choice(args.cpu),
            gpu=args.gpu,
        )
    if command == "cpu-options":
        return "\n".join(f"{flavor}:{vcpus}" for flavor, vcpus in CPU_OPTIONS)
    raise BudgetError(f"unknown command {command}")


def _cpu_choice(text: str | None) -> tuple[str, int] | None:
    if text is None:
        return None
    flavor, _, vcpus = text.partition(":")
    if not vcpus.isdigit():
        raise BudgetError(f"--cpu must be ID:VCPUS, got {text!r}")
    return flavor, int(vcpus)


def main(argv: Sequence[str] | None = None) -> int:
    """0 with the answer on standard output; 3 when the cap leaves no hours; 2 for any other refusal."""
    args = _build_parser().parse_args(argv)
    try:
        output = _run(args)
    except NoHoursLeft as error:
        print(error, file=sys.stderr)
        return 3
    except (BudgetError, OSError, ValueError) as error:
        print(f"budget: {error}", file=sys.stderr)
        return 2
    if output:
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
