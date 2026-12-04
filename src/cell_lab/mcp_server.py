"""An MCP server over stdio exposing the same verbs as the CLI.

JSON-RPC 2.0 over newline-delimited JSON, no SDK dependency. Each tool is a
thin call into the same functions the CLI uses, so the two cannot drift.

    claude mcp add cell-lab -- cLab-mcp
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

from . import presets as presets_module
from .doctor import diagnose
from .manifest import Manifest, ManifestError, differences
from .runners.factory import ALL_BACKENDS, ConfigError, build_runner
from .scaffold import control_for, file_sha256, scaffold, summary
from .schemas import ALL as SCHEMAS
from .service import evaluate, probe, rendered_prompt, reproduce, validate

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "cell-lab"

_BACKENDS = sorted(ALL_BACKENDS)


def _tools() -> list[dict[str, Any]]:
    """The tool list, with the warnings an agent needs in the descriptions."""
    return [
        {
            "name": "doctor",
            "description": (
                "Check whether this machine can run a screen: GPU and VRAM, "
                "installed packages, HF_TOKEN for the gated model repo, and "
                "whether a configured endpoint is reachable. Read 'blockers'."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "quantization": {
                        "type": "string",
                        "description": "Which VRAM floor to check. Default bnb-nf4.",
                    },
                    "check_network": {"type": "boolean", "default": True},
                },
            },
        },
        {
            "name": "dialects",
            "description": (
                "List the model input/output formats available. A dialect "
                "owns one model class's prompt template and output parsing; "
                "name one in the manifest's model.dialect. Use this before "
                "assuming the CellGemma format applies to another model."
            ),
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "presets",
            "description": (
                "List the bundled baselines and disease signatures. All of them "
                "are SYNTHETIC: they exercise the pipeline and measure nothing."
            ),
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "hash_file",
            "description": (
                "sha256 of a file, for the cell_context.sha256 or "
                "disease_signature.sha256 field of a manifest."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
        {
            "name": "scaffold_manifest",
            "description": (
                "Build a valid manifest from high-level parameters and write it "
                "to disk. Returns the run set id and 'needs_attention', which "
                "lists every field that is still a placeholder. A scaffolded "
                "manifest is runnable immediately but is not a real experiment "
                "until those are replaced."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "perturbation": {"type": "string"},
                    "cell_type": {"type": "string"},
                    "disease": {"type": "string"},
                    "smiles": {
                        "type": "string",
                        "description": "Required for a small molecule.",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["small_molecule", "crispr", "cytokine"],
                        "default": "small_molecule",
                    },
                    "genes": {"type": "array", "items": {"type": "string"}},
                    "context_preset": {"type": "string", "default": "toy-fibroblast"},
                    "signature_preset": {
                        "type": "string",
                        "default": "toy-inflammatory",
                    },
                    "baseline_file": {
                        "type": "string",
                        "description": "A real gene list, one symbol per line.",
                    },
                    "signature_up_file": {"type": "string"},
                    "signature_down_file": {"type": "string"},
                    "preamble": {
                        "type": "string",
                        "description": "Copied verbatim from the model repo.",
                    },
                    "revision": {"type": "string"},
                    "max_runs": {"type": "integer", "default": 4},
                    "block_size": {"type": "integer", "default": 2},
                    "out_dir": {"type": "string", "default": "."},
                    "with_control": {"type": "boolean", "default": False},
                    "control_smiles": {
                        "type": "string",
                        "description": (
                            "SMILES of a second compound. Builds a control "
                            "varying the perturbation rather than the cell "
                            "context, which is what tests whether the model "
                            "responds to the perturbation at all"
                        ),
                    },
                    "control_perturbation": {"type": "string"},
                    "smoke": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Fill the preamble with a labelled placeholder so "
                            "the pipeline can run before the real one is to hand."
                        ),
                    },
                },
                "required": ["perturbation"],
            },
        },
        {
            "name": "validate_manifest",
            "description": (
                "Check a manifest and return its hash, without spending GPU "
                "time. On rejection the error carries 'path', 'expected' and "
                "'fix', so one field can be patched and the call retried."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"manifest": {"type": "string"}},
                "required": ["manifest"],
            },
        },
        {
            "name": "render_prompt",
            "description": (
                "Return the exact prompt a manifest sends the model, with its "
                "sha256. Use it to check that a control differs in something "
                "the model sees: two manifests can differ only in fields the "
                "model never receives."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest": {"type": "string"},
                    "wrap_turns": {"type": "boolean"},
                },
                "required": ["manifest"],
            },
        },
        {
            "name": "evaluate_manifest",
            "description": (
                "Run a manifest in blocks until run-to-run overlap J is known "
                "to the precision the manifest asked for, and return the "
                "outcome (consistent, inconsistent or exhausted), the "
                "consensus gene set, the hypothesis checked part by part, "
                "warnings and one typed claim. With a control, read "
                "control.cross_overlap: if it matches each arm's own J, "
                "overlap is reading prompt stability. Read 'warnings' first. "
                "The stopping rule comes from the manifest, not this call."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest": {"type": "string"},
                    "control": {"type": "string"},
                    "record_dir": {"type": "string"},
                    "on_exists": {
                        "type": "string",
                        "enum": ["refuse", "replay", "overwrite"],
                        "description": (
                            "what to do when a record for this manifest hash "
                            "already exists; refuse by default"
                        ),
                    },
                    "experimental_scoring": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "also report the reversal score R. Experimental: "
                            "its sign can depend on its scoring parameters, "
                            "so it never sets the outcome or the claim"
                        ),
                    },
                    "backend": {"type": "string", "enum": _BACKENDS},
                    "endpoint": {"type": "string"},
                },
                "required": ["manifest"],
            },
        },
        {
            "name": "probe_prompt",
            "description": (
                "Send one raw prompt and show what came back. For debugging a "
                "backend. No stopping rule, not recorded, not citable."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "n": {"type": "integer", "default": 1},
                    "backend": {"type": "string", "enum": _BACKENDS},
                    "endpoint": {"type": "string"},
                },
                "required": ["prompt"],
            },
        },
        {
            "name": "reproduce_record",
            "description": (
                "Re-run an existing record's manifest on this machine and "
                "compare the result against what the record claims."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "record": {"type": "string"},
                    "record_dir": {"type": "string"},
                    "on_exists": {
                        "type": "string",
                        "enum": ["refuse", "replay", "overwrite"],
                        "description": (
                            "a replay lands on the same hash-keyed path as the "
                            "record it replays; replay by default, which writes "
                            "beside it under replays/"
                        ),
                    },
                    "experimental_scoring": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "also report the reversal score R. Experimental: "
                            "its sign can depend on its scoring parameters, "
                            "so it never sets the outcome or the claim"
                        ),
                    },
                    "backend": {"type": "string", "enum": _BACKENDS},
                    "endpoint": {"type": "string"},
                },
                "required": ["record"],
            },
        },
        {
            "name": "get_schema",
            "description": (
                "JSON Schema for a returned object: result, claim or progress."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": sorted(SCHEMAS)},
                },
                "required": ["name"],
            },
        },
    ]


def _runner_for(manifest: Manifest | None, args: dict[str, Any]) -> Any:
    return build_runner(
        manifest,
        backend=args.get("backend") or "",
        endpoint=args.get("endpoint") or "",
    )


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "doctor":
        return diagnose(
            quantization=args.get("quantization") or "bnb-nf4",
            check_network=args.get("check_network", True),
        )

    if name == "dialects":
        from . import dialects as dialects_module

        return {
            "default": dialects_module.DEFAULT,
            "dialects": dialects_module.available(),
        }

    if name == "presets":
        return {
            "presets": presets_module.available(),
            "warning": (
                "Every bundled preset is synthetic. It exercises the pipeline; "
                "it does not measure biology."
            ),
        }

    if name == "hash_file":
        path = Path(args["path"])
        return {
            "path": str(path),
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }

    if name == "scaffold_manifest":
        fields = dict(args)
        out_dir = Path(fields.pop("out_dir", "."))
        with_control = bool(fields.pop("with_control", False))
        control_smiles = str(fields.pop("control_smiles", "") or "")
        control_perturbation = str(fields.pop("control_perturbation", "") or "")
        fields["genes"] = tuple(fields.get("genes") or ())
        manifest, attention = scaffold(**fields)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = summary(manifest, attention)
        out["manifest"] = str(manifest.save(out_dir / "manifest.json"))
        if with_control or control_smiles:
            control = control_for(
                manifest,
                vary="perturbation" if control_smiles else "cell_context",
                perturbation=control_perturbation,
                smiles=control_smiles,
            )
            out["control"] = str(control.save(out_dir / "control.json"))
            out["control_varies"] = [
                d
                for d in differences(manifest, control)
                if not d.startswith(("lead.", "notes", "hypothesis."))
            ]
        return out

    if name == "validate_manifest":
        return validate(Manifest.load(args["manifest"]))

    if name == "render_prompt":
        return rendered_prompt(
            Manifest.load(args["manifest"]),
            wrap_turns=bool(args.get("wrap_turns", True)),
        )

    if name == "evaluate_manifest":
        manifest = Manifest.load(args["manifest"])
        control = Manifest.load(args["control"]) if args.get("control") else None
        result = evaluate(
            manifest,
            _runner_for(manifest, args),
            control=control,
            record_dir=args.get("record_dir"),
            on_exists=args.get("on_exists", "refuse"),
            experimental_scoring=bool(args.get("experimental_scoring", False)),
        )
        return result.to_dict()

    if name == "probe_prompt":
        return probe(
            args["prompt"],
            _runner_for(None, args),
            n=int(args.get("n", 1)),
        )

    if name == "reproduce_record":
        return reproduce(
            args["record"],
            _runner_for(None, args),
            record_dir=args.get("record_dir"),
            on_exists=args.get("on_exists", "replay"),
            experimental_scoring=bool(args.get("experimental_scoring", False)),
        )

    if name == "get_schema":
        return SCHEMAS[args["name"]]

    raise KeyError(f"unknown tool {name!r}")


def _result(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [
            {"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}
        ],
        "isError": is_error,
    }


def handle(message: dict[str, Any]) -> dict[str, Any] | None:
    """One JSON-RPC message in, one response out, or None for a notification."""
    method = message.get("method")
    request_id = message.get("id")

    if request_id is None:
        return None

    def ok(result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    if method == "initialize":
        from . import __version__

        return ok(
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
            }
        )

    if method == "tools/list":
        return ok({"tools": _tools()})

    if method == "tools/call":
        params = message.get("params") or {}
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            return ok(_result(_call(name, args)))
        except ManifestError as exc:
            return ok(_result({"error": "manifest", **exc.to_dict()}, is_error=True))
        except ConfigError as exc:
            return ok(_result({"error": "config", "detail": str(exc)}, is_error=True))
        except KeyError as exc:
            return ok(_result({"error": "unknown_tool", "detail": str(exc)}, is_error=True))
        except Exception as exc:
            return ok(
                _result(
                    {
                        "error": type(exc).__name__,
                        "detail": str(exc),
                        "traceback": traceback.format_exc(limit=4),
                    },
                    is_error=True,
                )
            )

    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def serve(
    stdin: Any = None, stdout: Any = None, *, on_line: Callable | None = None
) -> int:
    """Read newline-delimited JSON-RPC from stdin until it closes."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            response: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"parse error: {exc}"},
            }
        else:
            response = handle(message)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()
        if on_line is not None:
            on_line(response)
    return 0


def main() -> int:
    return serve()


def tool_document() -> dict[str, Any]:
    """The contents of ``tools.json``: the tool list as a static document.

    A framework that discovers tools by reading a file rather than speaking
    JSON-RPC can use this. ``tests/test_wrappers.py`` asserts the committed
    file matches, so the two cannot drift.
    """
    from . import __version__

    return {
        "schema": "cellgemma-agent-lab/tools/1",
        "name": SERVER_NAME,
        "version": __version__,
        "mcp_protocol_version": PROTOCOL_VERSION,
        "stdio_command": ["cLab-mcp"],
        "note": (
            "Generated from cell_lab.mcp_server._tools(). A test keeps this "
            "file in sync; do not edit by hand."
        ),
        "tools": _tools(),
    }


if __name__ == "__main__":
    raise SystemExit(main())
