"""Verified task reuse and the four Spartacus experiment modes."""

import argparse
import json
import shutil
import subprocess
import sys
from http.client import HTTPException
from os import environ
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from spartacus import Harness, config, models, provider
from spartacus.security import Policy

from .content import ContentReuse
from .datasets import common
from .minhash import LSHIndex, signature, similarity

DATASETS = Path(__file__).resolve().parent / "datasets"
MODEL = "gemini-3.5-flash-lite"
MAX_OUTPUT_TOKENS = 8192
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
PROMPT = "Read INSTRUCTIONS.md and task.json. Follow the instructions and write answer.json."
STATS = dict(tool_calls=0, model_requests=0, input_tokens=0, reuse_seconds=0.0,
             quota_wait_seconds=0.0, reused_tasks=0, reused_outputs=0)
HISTORY_FIELDS = {
    "tickets": {"resolution_id": "resolution_id"},
    "bugs": {"component": "component", "root_cause": "root_cause"},
    "docs": {"category": "category", "duplicate_of": "hid"},
}


class TaskReuse:
    """Index verified answers for one dataset and check candidate equivalence."""

    def __init__(self, dataset, threshold=0.80):
        self.dataset = dataset.split("-")[0]
        self.threshold = threshold
        self.index = LSHIndex()
        self.records = []

    def _text(self, task):
        if self.dataset == "citations":
            return task["raw"]
        return "\n".join((task.get("title", task.get("subject", "")),
                          task["body"], task.get("stacktrace", "")))

    def _key(self, task):
        normalize = common.norm_text
        if self.dataset == "citations":
            citation = task["citation"]
            return (common.norm_doi(citation.get("doi")), common.norm_title(citation["title"]),
                    tuple(common.norm_author(name) for name in citation["authors"]),
                    normalize(citation["venue"]), str(citation["year"]))
        if self.dataset == "tickets":
            return (normalize(task["product"]), common.norm_code(task["error_code"]),
                    normalize(task["platform"]), normalize(task["subject"]), normalize(task["body"]))
        if self.dataset == "bugs":
            return (task["exception"].split(".")[-1].lower(), common.norm_frame(task["top_frame"]),
                    common.norm_version(task["version"]), normalize(task["title"]),
                    normalize(task["body"]), normalize(task["stacktrace"]))
        if self.dataset == "docs":
            return normalize(task["title"]), normalize(task["body"])
        return common.norm_code(task["scenario"]), normalize(task["kind"]), task.get("target")

    def find(self, task):
        """Reuse only if the qualifying candidates agree on the answer."""
        query, key = signature(self._text(task)), self._key(task)
        answer = None
        for item_id in self.index.candidates(query):
            old_signature, old_key, old_answer = self.records[item_id]
            if key != old_key or similarity(query, old_signature) < self.threshold:
                continue
            if answer is not None and answer != old_answer:
                return None
            answer = old_answer
        return answer

    def add_verified(self, task, answer):
        """Index a trusted history record or an answer that passed verification."""
        value = signature(self._text(task))
        self.index.add(len(self.records), value)
        self.records.append((value, self._key(task), answer))

    def load_history(self, path):
        fields = HISTORY_FIELDS.get(self.dataset)
        answer_key = "verdict" if self.dataset == "citations" else "answer"
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                answer = (record[answer_key] if fields is None
                          else {key: record[field] for key, field in fields.items()})
                self.add_verified(record, answer)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _timed(stats, key, action, *args):
    started = perf_counter()
    result = action(*args)
    stats[key] += perf_counter() - started
    return result


def approve_answer_write(call, _reason):
    """Allow the agent to write its answer while keeping shell access disabled."""
    path = call["args"].get("path")
    return call["name"] == "write_file" and isinstance(path, str) and Path(path) == Path("answer.json")


def _backend(selected):
    config.load()
    return selected or ("openrouter" if environ.get("OPENROUTER_API_KEY") else "gemini")


def _openrouter_post(body, key):
    request = Request(OPENROUTER, json.dumps(body).encode("utf-8"),
                      {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    deadline = perf_counter() + 75
    try:
        with urlopen(request, timeout=30) as response:
            raw = bytearray()
            while chunk := response.read1(65536):
                if perf_counter() > deadline:
                    raise TimeoutError("OpenRouter response exceeded 75 seconds")
                raw.extend(chunk)
        return json.loads(raw)
    except HTTPError as error:
        raise RuntimeError(f"HTTP {error.code} from openrouter.ai") from error
    except (OSError, HTTPException, json.JSONDecodeError) as error:
        raise RuntimeError("OpenRouter response interrupted") from error


def _openrouter_complete(key, model, system, messages, tools):
    wire = provider._openai_wire(system, messages)
    pending = iter(())
    for message, entry in zip(messages, wire[1:] if system else wire):
        calls = message.get("tool_calls", ())
        if calls:
            pending = iter(call["id"] for call in calls)
            for sent, call in zip(entry["tool_calls"], calls):
                sent["id"] = call["id"]
            if calls[0].get("reasoning_details"):
                entry["reasoning_details"] = calls[0]["reasoning_details"]
        elif message["role"] == "tool":
            entry["tool_call_id"] = next(pending)

    body = {"model": "google/" + model, "messages": wire,
            "temperature": 0.4, "max_tokens": MAX_OUTPUT_TOKENS}
    if tools:
        body["tools"] = [{"type": "function", "function": tool["schema"]} for tool in tools]
    data = _openrouter_post(body, key)
    if not data.get("choices") or data["choices"][0].get("finish_reason") == "error":
        raise RuntimeError("OpenRouter returned an incomplete or failed completion.")
    reply = data["choices"][0]["message"]
    calls = [{"name": call["function"]["name"], "args": provider._loads(call["function"].get("arguments")),
              "id": call["id"], "reasoning_details": reply.get("reasoning_details")}
             for call in reply.get("tool_calls") or []]
    usage = data.get("usage") or {}
    return provider._reply([reply.get("content") or ""], calls,
                           usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def _run_agent(workdir, stats, use_content, request_pause, backend=None):
    content = ContentReuse() if use_content else None

    def on_event(kind, payload):
        if kind == "tool_start":
            stats["tool_calls"] += 1
        elif kind == "assistant":
            stats["model_requests"] += 1
            stats["input_tokens"] += payload["usage"]["input"]
            if request_pause:
                _timed(stats, "quota_wait_seconds", sleep, request_pause)
        elif kind == "tool_end" and content is not None:
            stats["reused_outputs"] += _timed(
                stats, "reuse_seconds", content.apply, payload["call"], agent.messages[-1]
            )

    agent = Harness(workdir=str(workdir), model=MODEL,
                    policy=Policy("safe", approver=approve_answer_write),
                    enable_subagents=False, persist=False, on_event=on_event,
                    budget_tokens=float("inf"))  # Keep reference outputs in the transcript.
    backend = _backend(backend)

    complete = provider.complete

    def complete_with_retry(model, system, messages, tools=None):
        for attempt in range(3):
            try:
                if backend == "openrouter":
                    return _openrouter_complete(environ["OPENROUTER_API_KEY"], model, system, messages, tools)
                return complete(model, system, messages, tools)
            except RuntimeError as error:
                detail = str(error)
                quota = detail == "HTTP 429 from openrouter.ai" or detail.startswith(
                    "HTTP 429 from generativelanguage.googleapis.com:"
                )
                transient = detail.startswith(("OpenRouter response interrupted", "OpenRouter returned an incomplete"))
                if detail.startswith("HTTP ") and detail.endswith(" from openrouter.ai"):
                    transient = detail.split()[1].startswith("5")
                if attempt == 2 or not (quota or transient):
                    raise
                if quota:
                    print("API quota reached. Waiting 60 seconds before retrying this request.",
                          file=sys.stderr, flush=True)
                    _timed(stats, "quota_wait_seconds", sleep, 60)
                else:
                    sleep(2 ** (attempt + 1))

    gemini = models.settings("gemini")
    saved_gemini = gemini.copy()
    if backend == "gemini":
        gemini.update(keys=("GEMINI_API_KEY", "SPARTACUS_API_KEY"),
                      max_output=MAX_OUTPUT_TOKENS)
    provider.complete = complete_with_retry
    try:
        agent.run(PROMPT)
    finally:
        provider.complete = complete
        if backend == "gemini":
            gemini.update(saved_gemini)


def run_task(dataset, task_path, reuse=None, use_content=False, request_pause=0, backend=None):
    """Find or generate an answer, then grade it with the supplied verifier."""
    task = _read_json(task_path)
    stats = STATS.copy()
    answer = _timed(stats, "reuse_seconds", reuse.find, task) if reuse is not None else None

    with TemporaryDirectory(prefix="480-hw2-") as directory:
        workdir = Path(directory)
        answer_path = workdir / "answer.json"
        if answer is not None:
            answer_path.write_text(json.dumps(answer), encoding="utf-8")
            stats["reused_tasks"] = 1
        else:
            env = dataset / "env"
            for file in env.iterdir():
                if file.is_file():
                    shutil.copyfile(file, workdir / file.name)
            if task.get("scenario"):
                scenarios = {common.norm_code(folder.name): folder
                             for folder in (env / "scenarios").iterdir() if folder.is_dir()}
                shutil.copytree(scenarios[common.norm_code(task["scenario"])], workdir, dirs_exist_ok=True)
            shutil.copyfile(task_path, workdir / "task.json")
            _run_agent(workdir, stats, use_content, request_pause, backend)

        command = [sys.executable, str(dataset / "verify.py"), "--tid", task["tid"],
                   "--answer", str(answer_path)]
        verdict = subprocess.run(command, stdout=subprocess.DEVNULL).returncode
        if verdict == 0 and reuse is not None and answer is None:
            _timed(stats, "reuse_seconds", reuse.add_verified, task, _read_json(answer_path))
        return verdict, stats


def run_baseline(dataset, task_path):
    """Run one baseline task and return the verifier's exit code."""
    return run_task(dataset, task_path)[0]


def main():
    parser = argparse.ArgumentParser(description="Run and verify assignment tasks.")
    datasets = sorted(path.parent.name for path in DATASETS.glob("*/verify.py"))
    parser.add_argument("dataset", choices=datasets)
    parser.add_argument("tid", nargs="?", help="Task ID. Defaults to the first ID alphabetically.")
    parser.add_argument("--mode", choices=("baseline", "task", "content", "both"), default="baseline")
    parser.add_argument("--provider", choices=("gemini", "openrouter"),
                        help="Use a specific API. Defaults to OpenRouter when configured.")
    parser.add_argument("--all", action="store_true", help="Run every task in sequence order.")
    parser.add_argument("--limit", type=int, help="With --all, run a fixed sample of N tasks.")
    parser.add_argument("--rpm", type=int, help="Pace a serial run for a requests-per-minute limit.")
    parser.add_argument("--threshold", type=float, default=0.80, help="Minimum task similarity.")
    args = parser.parse_args()
    if args.all and args.tid:
        parser.error("Choose a task ID or --all.")
    if args.limit is not None and (not args.all or args.limit < 1):
        parser.error("--limit requires --all and a positive task count.")
    if args.rpm is not None and args.rpm < 1:
        parser.error("--rpm must be positive.")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    backend = _backend(args.provider)
    if args.provider:
        key_name = "GEMINI_API_KEY" if backend == "gemini" else "OPENROUTER_API_KEY"
        if not environ.get(key_name):
            parser.error(f"--provider {backend} requires {key_name}.")

    started = perf_counter()
    dataset = DATASETS / args.dataset
    tasks = sorted((dataset / "env" / "incoming").glob("*.json"))
    if not tasks:
        parser.error(f"No incoming tasks in {args.dataset}")
    if args.all:
        tasks.sort(key=lambda path: _read_json(path)["seq"])
        if args.limit is not None and args.limit < len(tasks):
            indices = sorted(Random(0).sample(range(len(tasks)), args.limit))
            tasks = [tasks[index] for index in indices]
    elif args.tid:
        tasks = [path for path in tasks if path.stem == args.tid]
        if not tasks:
            parser.error(f"No incoming task {args.tid!r} in {args.dataset}")
    else:
        tasks = tasks[:1]

    reuse = None
    totals = dict(STATS, passed=0)
    if args.mode in ("task", "both"):
        reuse = TaskReuse(args.dataset, args.threshold)
        _timed(totals, "reuse_seconds", reuse.load_history, dataset / "env" / "history.jsonl")
    pause = 60 / args.rpm if args.rpm else 0
    for path in tasks:
        verdict, stats = run_task(dataset, path, reuse, args.mode in ("content", "both"), pause, backend)
        totals["passed"] += verdict == 0
        for name, value in stats.items():
            totals[name] += value
        if not args.all:
            print(f"{'PASS' if verdict == 0 else 'FAIL'} {args.dataset}/{path.stem}")

    totals.update(dataset=args.dataset, mode=args.mode, tasks=len(tasks),
                  provider="openrouter" if backend == "openrouter" else "google-direct",
                  model="google/" + MODEL if backend == "openrouter" else MODEL,
                  accuracy=totals["passed"] / len(tasks), seconds=perf_counter() - started)
    print(json.dumps(totals))
    return 0 if args.all else verdict


if __name__ == "__main__":
    sys.exit(main())
