# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Checks agents against their contracts.

A contract is the schema a delegation to an agent must match (`accepts`) and
the result the agent owes back (`produces`). This backs the `validate-schema`
builtin hook and `runtime.py validate`.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any

from framework import harnesses, jsonio, paths, utils

Path = pathlib.Path
TpuAgentSuiteError = utils.TpuAgentSuiteError

# Turns the `validate-schema` builtin into a no-op, so every delegation request
# and subagent deliverable is allowed through unchecked.
# Note: Hook dispatch executes the built copy in the installed package
# directory (e.g. ~/.tpu-agent-suite/packages/<package_tag>/framework/ or the
# staged dist). Editing this constant in the source tree applies to future
# package builds; to disable verification in an already-built or installed
# environment via the constant, edit the built agent_contracts.py directly.
# Alternatively, set the TPU_AGENT_SUITE_DISABLE_SCHEMA_VERIFIERS environment
# variable to disable verification for any existing install without editing
# files or rebuilding.
DISABLE_SCHEMA_VERIFIERS = False
DISABLE_SCHEMA_VERIFIERS_ENV_VAR = "TPU_AGENT_SUITE_DISABLE_SCHEMA_VERIFIERS"


def validate_json_file(schema_path: Path, instance_path: Path) -> list[str]:
    """Validate a JSON instance against a JSON schema file."""
    instance = jsonio.load_json(instance_path)
    schema = jsonio.load_json(schema_path)
    errors = utils.validate_instance(instance, schema)
    if not errors and "artifacts" in schema.get("properties", {}):
        errors = check_completed_has_artifact(instance)
    if not errors:
        errors = check_status_payload(schema, instance, schema_path.name)
    return errors


def check_completed_has_artifact(instance: Any) -> list[str]:
    """Require a `completed` result to include at least one artifact entry."""
    if not isinstance(instance, dict):
        return []
    if instance.get("status") != "completed":
        return []
    artifacts = instance.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return [
            "$: a completed result must carry at least one artifact;"
            " write the output under the run's artifacts directory"
        ]
    return []


def evidence_problems(schema: dict[str, Any], result: Any,
                      run_id: str) -> list[str]:
    """Check every value the schema marks with `x-evidence` against the run.

    An `artifact` must exist inside the run's artifacts directory; a relative
    path is read from there or from the run directory. A `job_id` must be a
    compute job of this run. An empty marked field is treated as absent, but
    an empty entry in a marked list is not.
    """
    from framework.compute.drivers import jobs  # noqa: PLC0415

    artifacts_dir = (paths.get_runs_root() / run_id / "artifacts").resolve()
    problems: list[str] = []

    def check_artifact(where: str, value: str) -> None:
        path = Path(value).expanduser()
        candidates = ([path] if path.is_absolute() else
                      [artifacts_dir / path, artifacts_dir.parent / path])
        found = next((c.resolve() for c in candidates if c.exists()), None)
        if found is None:
            problems.append(f"{where}: '{value}' does not exist")
        elif artifacts_dir not in found.parents:
            problems.append(f"{where}: '{value}' is not inside this run's"
                            f" artifacts directory, {artifacts_dir}")

    def check_job(where: str, value: str) -> None:
        record = jobs.JobRecord.load(value)
        if record is None:
            problems.append(f"{where}: '{value}' is not a compute job")
        elif record.run_id != run_id:
            problems.append(f"{where}: job '{value}' belongs to run"
                            f" '{record.run_id or 'none'}', not this run")

    def walk(node: Any, value: Any, where: str, in_list: bool = False) -> None:
        if not isinstance(node, dict):
            return
        # Only the alternatives the value matches, as `oneOf` picks its branch:
        # another branch may use the same field for something else.
        for alternative in [
                *(node.get("oneOf") or []), *(node.get("anyOf") or [])
        ]:
            if (isinstance(alternative, dict)
                    and not utils.validate_instance(value, alternative)):
                walk(alternative, value, where, in_list)
        kind = node.get("x-evidence")
        if isinstance(value, str) and kind in ("artifact", "job_id"):
            if not value.strip():
                if in_list:
                    problems.append(f"{where}: empty {kind}")
            elif kind == "artifact":
                check_artifact(where, value)
            else:
                check_job(where, value)
        elif isinstance(value, dict):
            properties = node.get("properties") or {}
            extra = node.get("additionalProperties")
            for key, item in value.items():
                child = properties.get(key, extra)
                walk(child, item, f"{where}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(node.get("items"), item, f"{where}[{index}]", True)

    walk(schema, result, "$")
    # A mark repeated across `oneOf` alternatives reports a value once.
    return list(dict.fromkeys(problems))


def check_status_payload(schema: dict[str, Any],
                         instance: Any,
                         schema_name: str = "") -> list[str]:
    """Check that `instance` has non-empty values for fields listed in `schema['status_requires'][status]`."""
    if not isinstance(schema, dict) or not isinstance(instance, dict):
        return []
    rules = schema.get("status_requires")
    if not isinstance(rules, dict):
        return []
    expected = rules.get(str(instance.get("status")))
    if not expected or not isinstance(expected, list):
        return []

    missing = [
        field for field in expected
        if field not in instance or instance[field] in (None, "", [], {})
    ]
    if missing:
        label = str(schema.get("$id") or schema_name or "result")
        status = str(instance.get("status"))
        return [
            f"$: a {label} reporting '{status}' must carry"
            f" {', '.join(missing)}; add them, or report the status that"
            " matches what the work produced -- for work that did not reach"
            f" an answer, that status with a failure_reason, not '{status}'"
        ]
    return []


def _load_build_info(package: str) -> dict[str, Any]:
    """The installed package's `tpu-agent-suite-build.json`, or {}."""
    try:
        package_root = paths.get_installed_package_root(package)
    except TpuAgentSuiteError as exc:
        print(f"runtime: build info lookup skipped -- {exc}", file=sys.stderr)
        return {}
    build_file = package_root / "tpu-agent-suite-build.json"
    try:
        build = jsonio.load_json(build_file) if build_file.is_file() else {}
    except Exception:
        build = {}
    return build if isinstance(build, dict) else {}


def _contract_schemas(
    package: str,
    build: dict[str, Any],
    agent_name: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return the accepts and produces schemas for `agent_name`, if any."""
    contracts = build.get("contracts") or {}
    contract = contracts.get(agent_name) if agent_name else None
    if not contract and ":" in agent_name:
        contract = contracts.get(agent_name.split(":", 1)[1])
    if not contract:
        return None, None
    package_root = paths.get_installed_package_root(package)

    def _load_schema(rel_path: str) -> dict[str, Any] | None:
        if not rel_path:
            return None
        candidate = package_root / rel_path
        if candidate.is_file():
            try:
                return jsonio.load_json(candidate)
            except Exception:
                return None
        return None

    return (_load_schema(contract.get("accepts", "")),
            _load_schema(contract.get("produces", "")))


def _resolve_agent_contract(
    package: str,
    workspace: Path,
    agent_name: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load the build file, then return `agent_name`'s two schemas."""
    del workspace
    return _contract_schemas(package, _load_build_info(package), agent_name)


def _graph_from_build(
    build: dict[str,
                Any]) -> tuple[dict[str, list[str]], list[str] | None, int]:
    """The delegation graph a build publishes: edges, roots, depth cap."""
    block = build.get("delegation") or {}
    edges = {
        str(name): [str(target) for target in targets or []]
        for name, targets in (block.get("graph") or {}).items()
    }
    roots = block.get("roots")
    roots = [str(target)
             for target in roots] if isinstance(roots, list) else None
    return edges, roots, int(block.get("max_depth") or 0)


def delegation_graph(
        package: str) -> tuple[dict[str, list[str]], list[str] | None, int]:
    """The package's published delegation graph: edges, roots, depth cap.

    `roots` is what the main session may call with no skill active, or None
    if the build did not publish it. An empty graph means none was published;
    callers then skip the checks, so an older package still runs.
    """
    return _graph_from_build(_load_build_info(package))


def _delegation_edge_problem(build: dict[str, Any], event_payload: dict[str,
                                                                        Any],
                             callee: str) -> str | None:
    """Check that the caller is allowed to delegate to `callee`.

    Returns an error message if not, or None if the delegation is allowed.
    """
    edges, roots, _ = _graph_from_build(build)
    if not edges:
        return None
    nodes = set(edges).union(*edges.values())
    # Skills are entry points the main session runs, so like the main session
    # they may call the harness's own agents.
    skills = set(build.get("skill_allowed_tools") or {})
    caller = str(event_payload.get("caller") or "")
    ctx = event_payload.get("context") or {}
    if caller:
        if caller not in edges:
            print(
                f"runtime: delegation graph check skipped -- caller"
                f" '{caller}' is not in the package's graph",
                file=sys.stderr)
            return None
        if callee not in nodes and caller in skills:
            return None
        # A package agent may call only its declared delegates, so it can't
        # reach other package agents through a harness agent.
        label, allowed = f"'{caller}'", edges[caller]
    else:
        if callee not in nodes:
            return None
        adaptor = harnesses.get(str(ctx.get("harness") or ""))
        raw = event_payload.get("raw_input")
        unnamed_subagent = isinstance(raw, dict) and bool(raw.get("agent_id"))
        if (adaptor is None or not adaptor.caller_field_verified
                or unnamed_subagent):
            # The call may come from a subagent the harness didn't name,
            # so it can't be held to the main session's targets.
            return None
        from framework import run_state  # noqa: PLC0415

        session_id = str(ctx.get("session_id") or "")
        skill = (jsonio.load_json_or_empty(
            run_state.get_active_skill_file(session_id)).get("skill")
                 if session_id else None)
        if skill in edges:
            label, allowed = f"the '{skill}' skill", edges[skill]
        elif roots is not None:
            label, allowed = "the main session", roots
        else:
            return None
    if callee in allowed:
        return None
    return (f"{label} may not delegate to '{callee}'. Allowed targets:"
            f" {', '.join(allowed) or 'none'}.")


def _delegation_denial_reason(
    subagent_name: str,
    errors: list[str],
    accepts_schema: dict[str, Any],
) -> str:
    """Format an `accepts` schema denial message, with the schema's example."""
    reason = (f"Delegation payload to '{subagent_name}' violated accepts"
              " schema: " + "; ".join(errors))

    example = utils.load_schema_example(accepts_schema)
    if example is not None:
        reason += ("\n\nExpected payload schema example:\n```json\n"
                   f"{json.dumps(example, indent=2)}\n```")
    return reason


def _check_session_run_id(schema: dict[str, Any], payload: Any,
                          ctx_run_id: str | None) -> list[str]:
    """Reject payloads whose `run_id` disagrees with the active session's run."""
    if (not ctx_run_id or not isinstance(payload, dict)
            or "run_id" not in schema.get("properties", {})):
        return []
    got = payload.get("run_id")
    if isinstance(got, str) and got != ctx_run_id:
        return [
            f"$.run_id: '{got}' does not match this session's run_id "
            f"'{ctx_run_id}' (do not copy example run_ids)."
        ]
    return []


def result_problems(schema: dict[str, Any],
                    result: Any,
                    run_id: str | None = None) -> list[str]:
    """Everything wrong with `result` against a `produces` schema.

    The schema itself, a `completed` result with no artifact, and a status
    missing the fields it requires: the rules `SubagentStop` enforces. Given
    `run_id`, the result's `run_id` must match it, and a valid result's
    evidence is checked against that run.
    """
    problems = list(utils.validate_instance(result, schema))
    if "artifacts" in schema.get("properties", {}):
        problems += check_completed_has_artifact(result)
    problems += check_status_payload(schema, result)
    problems += _check_session_run_id(schema, result, run_id)
    if run_id and not problems:
        problems += evidence_problems(schema, result, run_id)
    return problems


def contract_problems(package: str,
                      agent_name: str,
                      payload: Any,
                      *,
                      result: bool,
                      run_id: str | None = None) -> list[str]:
    """Check a request (`accepts`) or a result (`produces`) for an agent.

    Empty when schema verification is disabled or the agent has no such
    contract, the same as the `validate-schema` builtin.
    """
    if _schema_verifiers_disabled():
        return []
    accepts, produces = _resolve_agent_contract(package, Path.cwd(),
                                                agent_name)
    schema = produces if result else accepts
    if not schema:
        return []
    if result:
        return result_problems(schema, payload, run_id)
    return (utils.validate_instance(payload, schema) +
            _check_session_run_id(schema, payload, run_id))


def _schema_verifiers_disabled() -> bool:
    """Whether schema verification is turned off for this run."""
    return DISABLE_SCHEMA_VERIFIERS or bool(
        os.environ.get(DISABLE_SCHEMA_VERIFIERS_ENV_VAR, "").strip())


SCHEMA_CHECKS_FILENAME = "schema_checks.jsonl"


def record_schema_check(direction: str,
                        subagent: str,
                        errors: list[str],
                        run_id: str | None = None) -> None:
    """Append one schema validation outcome to the run's schema ledger (best-effort)."""
    clean_run_id = run_id.strip() if isinstance(run_id, str) else ""
    if (not clean_run_id or "/" in clean_run_id or "\\" in clean_run_id
            or clean_run_id in (".", "..")):
        return

    record = {
        "direction": direction,
        "subagent": subagent,
        "compliant": not errors,
        "errors": list(errors),
    }
    try:
        ledger = (paths.get_runs_root() / clean_run_id / "artifacts" /
                  SCHEMA_CHECKS_FILENAME)
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass


def _result_denial(subagent: str, message: str,
                   schema: dict[str, Any]) -> dict[str, Any]:
    """Refuse a subagent result, showing the schema's example if it has one."""
    example = utils.load_schema_example(schema)
    if example is not None:
        message += ("\n\nExpected output schema example:\n```json\n"
                    f"{json.dumps(example, indent=2)}\n```")
    return {"decision": "deny", "reason": message, "followup_message": message}


def _validate_delegate_request(
    event_payload: dict[str, Any],
    build: dict[str, Any],
    subagent: str,
    schema: dict[str, Any] | None,
    run_id: str | None,
) -> dict[str, Any]:
    """Check a delegation: the graph edge, then the request itself."""
    if event_payload.get("tool", "") != "delegate":
        return {"decision": "allow"}
    edge_problem = _delegation_edge_problem(build, event_payload, subagent)
    if edge_problem:
        record_schema_check("accepts", subagent, [edge_problem], run_id=run_id)
        return {"decision": "deny", "reason": edge_problem}
    if not schema:
        return {"decision": "allow"}

    prompt_val = (event_payload.get("args") or {}).get("prompt")
    ctx = event_payload.get("context") or {}
    adaptor = harnesses.get(str(ctx.get("harness") or ""))
    if adaptor is not None and adaptor.is_encrypted_delegation(prompt_val):
        # Codex multi-agent V2 encrypts the prompt, so only the graph check
        # above can apply. The run reaches the child through the
        # SubagentStart hook instead, and its result is still checked.
        return {"decision": "allow"}

    schema_props = schema.get("properties", {})
    payload, parse_error = utils.extract_single_json_object(prompt_val)
    routing_keys = {"subagent"}
    if payload is not None:
        request = {
            k: v
            for k, v in payload.items()
            if k not in routing_keys or k in schema_props
        }
    elif parse_error is None and "prompt" in schema_props:
        # Plain text with no JSON object in it is the request's `prompt`.
        request = {"prompt": prompt_val or ""}
    else:
        request = None
        val_errors = [
            "$: " + (parse_error
                     or "no JSON object in the delegation prompt; send one")
        ]
    # The session's run is written into the request rather than trusted to
    # the model: whatever run_id the caller sent is replaced.
    stamp = bool(run_id) and "run_id" in schema_props
    if request is not None:
        if stamp:
            request["run_id"] = run_id
        val_errors = utils.validate_instance(request, schema)
    rewrite = (not val_errors and stamp
               and (payload or {}).get("run_id") != run_id)
    if not rewrite:
        # A rewritten request is recorded by dispatch once it knows the new
        # prompt reached the harness's arguments.
        record_schema_check("accepts", subagent, val_errors, run_id=run_id)
    if val_errors:
        return {
            "decision": "deny",
            "reason": _delegation_denial_reason(subagent, val_errors, schema)
        }
    if not rewrite:
        return {"decision": "allow"}
    if payload is None:
        new_prompt = json.dumps(request)
    elif isinstance(prompt_val, dict):
        new_prompt = json.dumps({**payload, "run_id": run_id})
    else:
        new_prompt = utils.replace_single_json_object(
            str(prompt_val), {
                **payload, "run_id": run_id
            })
    return {"decision": "allow", "updated_args": {"prompt": new_prompt}}


def _validate_subagent_result(
    event_payload: dict[str, Any],
    subagent: str,
    schema: dict[str, Any] | None,
    run_id: str | None,
) -> dict[str, Any]:
    """Check a subagent's final message against its produces schema."""
    if not schema:
        return {"decision": "allow"}
    result, parse_error = utils.extract_single_json_object(
        event_payload.get("output"))
    if result is None:
        reason = parse_error or "no JSON object in output"
        record_schema_check("produces", subagent, [reason], run_id=run_id)
        return _result_denial(
            subagent,
            f"Subagent '{subagent}' output must be exactly one JSON object"
            f" conforming to its produces schema: {reason}.", schema)
    errors = result_problems(schema, result, run_id)
    record_schema_check("produces", subagent, errors, run_id=run_id)
    if not errors:
        return {"decision": "allow"}
    return _result_denial(
        subagent,
        f"Subagent '{subagent}' output violated produces contract: " +
        "; ".join(errors), schema)


def builtin_validate_schema(
    package: str,
    workspace: Path,
    event_payload: dict[str, Any] | None = None,
    **_kwargs: Any,
) -> dict[str, Any]:
    """Builtin hook handler to deterministically validate payload contracts and deliverables."""
    del workspace
    if not event_payload or _schema_verifiers_disabled():
        return {"decision": "allow"}
    event_type = event_payload.get("event", "")
    subagent = str(event_payload.get("subagent") or "")
    run_id = (event_payload.get("context") or {}).get("run_id")
    build = _load_build_info(package)
    accepts, produces = _contract_schemas(package, build, subagent)
    if event_type == "PreToolUse":
        return _validate_delegate_request(event_payload, build, subagent,
                                          accepts, run_id)
    if event_type == "SubagentStop":
        return _validate_subagent_result(event_payload, subagent, produces,
                                         run_id)
    return {"decision": "allow"}
