"""Validate and run generated pure functions for the fixed toy fixture set."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

FIXTURES = json.loads(Path(__file__).with_name("tasks.json").read_text(encoding="utf-8"))
TASKS = {row["id"]: row for row in FIXTURES}
FIXTURE_SHA256 = hashlib.sha256(
    json.dumps(FIXTURES, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
SAFE_FUNCTIONS = {"abs": abs, "bool": bool, "int": int, "len": len, "max": max, "min": min,
                  "round": round, "str": str}
SAFE_METHODS = {"casefold", "lower", "replace", "strip", "upper", "zfill"}
NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.If, ast.IfExp, ast.Assign,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.List, ast.Tuple, ast.Dict, ast.Subscript, ast.Slice, ast.JoinedStr, ast.FormattedValue, ast.Call,
    ast.Attribute, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub,
    ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Gt, ast.GtE, ast.Lt, ast.LtE,
)


def source_text(raw):
    # Extract the code from a Markdown code block, or return the raw text.
    fenced = re.search(r"```(?:python)?\s*\n?(.*?)```", raw, flags=re.S | re.I)
    return (fenced.group(1) if fenced else raw).strip()


def candidate_function(task, source):
    # Check model-written code against an allowlist, then load its function.
    #
    # The code is parsed into a syntax tree first. Anything outside the allowed
    # syntax, calls, size or signature raises ValueError before the code runs.
    if len(source) > 2500:
        raise ValueError("Candidate too large")
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    if len(nodes) > 140 or any(not isinstance(node, NODES) for node in nodes):
        raise ValueError("Only a bounded pure-function subset is accepted")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Produce one top-level function")
    fn = tree.body[0]
    name = task["signature"].split("(")[0]
    args = fn.args
    if (fn.name != name or [n.arg for n in args.args] != task["args"] or args.posonlyargs or
        args.vararg or args.kwarg or args.kwonlyargs or args.defaults or fn.decorator_list or
        fn.returns or any(node.annotation for node in args.args)):
        raise ValueError("Function signature differs from the issue")
    for node in nodes:
        if isinstance(node, ast.FunctionDef) and node is not fn:
            raise ValueError("Nested functions are excluded")
        if isinstance(node, ast.Name) and "__" in node.id:
            raise ValueError("Internal names are excluded")
        if isinstance(node, ast.Constant) and (
            isinstance(node.value, str) and len(node.value) > 100 or
            type(node.value) in (int, float) and abs(node.value) > 10000
        ):
            raise ValueError("Candidate constant exceeds fixture limits")
        if isinstance(node, ast.Attribute) and node.attr not in SAFE_METHODS:
            raise ValueError("Access restricted to basic string methods")
        if isinstance(node, ast.Call):
            target = node.func
            if not (
                isinstance(target, ast.Name) and target.id in SAFE_FUNCTIONS
                or isinstance(target, ast.Attribute) and target.attr in SAFE_METHODS
            ):
                raise ValueError("Call is outside this fixture evaluator")
    namespace = {"__builtins__": SAFE_FUNCTIONS}
    exec(compile(tree, "<fixture-candidate>", "exec"), namespace)
    return namespace[name]


def score_locally(task, source, split):
    # Run one candidate on the public or hidden cases and count the passes.
    #
    # Both the type and the value must match. Rejected code is marked invalid.
    cases = task[split]
    try:
        function = candidate_function(task, source)
    except (ValueError, SyntaxError) as error:
        return {"passed": 0, "total": len(cases), "valid": False, "error": str(error)}
    failures = []
    for args, expected in cases:
        try:
            result = function(*args)
            if type(result) is not type(expected) or result != expected:
                failures.append({"input": args, "expected": expected, "actual": repr(result)[:120]})
        except (ArithmeticError, ValueError, TypeError, AttributeError, IndexError, KeyError, NameError, MemoryError) as error:
            failures.append({"input": args, "expected": expected, "error": type(error).__name__})
    return {"passed": len(cases) - len(failures), "total": len(cases), "valid": True, "failures": failures}


def score(task, source, split):
    # Score a candidate in a separate process with a two-second timeout.
    #
    # The child process runs this file and limits its own CPU time and memory.
    # A crash or timeout is returned as an invalid result, not raised.
    if os.name == "nt":
        raise OSError("The evaluator needs POSIX resource limits; run it on Linux or WSL")
    if len(source) > 2500:
        return {"passed": 0, "total": len(task[split]), "valid": False, "error": "Candidate too large"}
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())], check=True, timeout=2.0,
            input=json.dumps({"task_id":task["id"], "source":source, "split":split}),
            capture_output=True, text=True,
        )
        return json.loads(result.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError):
        return {"passed": 0, "total": len(task[split]), "valid": False, "error": "Candidate worker exceeded limits or failed"}


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    limit = 128 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    request = json.load(sys.stdin)
    print(json.dumps(score_locally(TASKS[request["task_id"]], request["source"], request["split"])))
