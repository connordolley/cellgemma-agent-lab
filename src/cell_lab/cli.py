"""Command line entry point. One JSON object to stdout per verb, nothing else.

Progress goes to stderr so it cannot corrupt that object. Exit 0 the call
succeeded, 2 the manifest was rejected, 3 the backend failed. An unconvincing
result still exits 0; read ``outcome`` and ``warnings``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import dialects as dialects_module
from . import presets as presets_module
from .doctor import diagnose
from .manifest import DecodingSpec, Manifest, ManifestError
from .record import ON_EXISTS, RecordExists
from .runners.factory import ALL_BACKENDS, ConfigError, build_runner
from .scaffold import control_for, file_sha256, scaffold, summary
from .schemas import ALL as SCHEMAS
from .service import evaluate, probe, rendered_prompt, reproduce, validate


def _emit(payload: dict) -> int:
    json.dump(payload, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


def _note(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _event(mode: str, **fields) -> None:
    """Progress for a program, not for a person watching a terminal.

    Goes to stderr either way, so stdout stays exactly one JSON object.
    """
    if mode == "none":
        return
    if mode == "jsonl":
        print(
            json.dumps({"schema": "cellgemma-agent-lab/progress/1", **fields}),
            file=sys.stderr,
            flush=True,
        )
        return
    parts = [f"{k}={v}" for k, v in fields.items() if k != "event" and v is not None]
    _note(f"{fields.get('event', '')}: {' '.join(parts)}")


def _build_runner(args: argparse.Namespace, manifest: Manifest | None = None):
    """One resolution path for every verb: arguments, manifest, environment."""
    return build_runner(
        manifest,
        backend=args.backend,
        endpoint=args.endpoint,
        api_key=args.api_key,
        model=args.model,
        revision=args.revision,
        quantization=args.quantization,
        timeout_s=args.timeout,
    )


def cmd_doctor(args: argparse.Namespace) -> int:
    report = diagnose(
        quantization=args.quantization or "bnb-nf4",
        check_network=not args.no_network,
    )
    return _emit(report)


def cmd_dialects(args: argparse.Namespace) -> int:
    return _emit(
        {
            "schema": "cellgemma-agent-lab/dialects/1",
            "default": dialects_module.DEFAULT,
            "dialects": dialects_module.available(),
            "note": (
                "A dialect owns one model class's input and output format. "
                "Supporting a new model is a new dialect module, not a new "
                "manifest field. Name one in model.dialect."
            ),
        }
    )


def cmd_presets(args: argparse.Namespace) -> int:
    return _emit(
        {
            "schema": "cellgemma-agent-lab/presets/1",
            "presets": presets_module.available(),
            "warning": (
                "Every bundled preset is synthetic. It exercises the pipeline; "
                "it does not measure biology."
            ),
        }
    )


def cmd_hash(args: argparse.Namespace) -> int:
    out = []
    for path in args.files:
        out.append(
            {
                "path": str(path),
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    return _emit({"schema": "cellgemma-agent-lab/hash/1", "files": out})


def cmd_init(args: argparse.Namespace) -> int:
    preamble = (
        Path(args.preamble_file).read_text(encoding="utf-8")
        if args.preamble_file
        else ""
    )
    manifest, attention = scaffold(
        perturbation=args.perturbation,
        cell_type=args.cell_type,
        disease=args.disease,
        smiles=args.smiles,
        kind=args.kind,
        genes=tuple(args.genes or ()),
        context_preset=args.context_preset,
        signature_preset=args.signature_preset,
        baseline_file=args.baseline_file,
        signature_up_file=args.signature_up_file,
        signature_down_file=args.signature_down_file,
        preamble=preamble,
        revision=args.revision or "",
        max_runs=args.max_runs,
        block_size=args.block_size,
        max_new_tokens=args.max_new_tokens,
        backend=args.backend or "",
        smoke=args.smoke_test,
    )
    out = {"schema": "cellgemma-agent-lab/init/1", **summary(manifest, attention)}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest.save(out_dir / "manifest.json")
    out["manifest"] = str(manifest_path)
    if args.with_control or args.control_smiles or args.control_perturbation:
        control = control_for(
            manifest,
            vary="perturbation"
            if (args.control_smiles or args.control_genes)
            else "cell_context",
            perturbation=args.control_perturbation,
            smiles=args.control_smiles,
            genes=tuple(args.control_genes or ()),
        )
        out["control"] = str(control.save(out_dir / "control.json"))
        out["control_varies"] = [
            d
            for d in __import__(
                "cell_lab.manifest", fromlist=["differences"]
            ).differences(manifest, control)
            if not d.startswith(("lead.", "notes", "hypothesis."))
        ]

    if args.smoke_test:
        runner = build_runner(manifest, backend=args.backend or "fake")
        result = evaluate(
            manifest, runner, record_dir=args.record_dir, on_exists="overwrite"
        )
        out["smoke_test"] = {
            "backend": runner.describe().get("backend"),
            "n_runs": result.n_runs,
            "outcome": result.outcome,
            "record": result.record_path,
            "warnings": result.warnings,
            "note": (
                "The plumbing works. The numbers do not mean anything: the "
                "inputs are synthetic and the preamble is a placeholder."
            ),
        }
    return _emit(out)


def cmd_validate(args: argparse.Namespace) -> int:
    return _emit(validate(Manifest.load(args.manifest)))


def cmd_prompt(args: argparse.Namespace) -> int:
    return _emit(
        rendered_prompt(Manifest.load(args.manifest), wrap_turns=not args.no_wrap)
    )


def cmd_evaluate(args: argparse.Namespace) -> int:
    manifest = Manifest.load(args.manifest)
    control = Manifest.load(args.control) if args.control else None
    runner = _build_runner(args, manifest)

    def report(runset) -> None:
        agreement = runset.agreement
        _event(
            args.progress,
            event="block",
            run_set_id=manifest.run_set_id,
            n_runs=runset.n,
            overlap=None if agreement is None else round(agreement.overlap, 4),
        )

    _event(
        args.progress,
        event="started",
        run_set_id=manifest.run_set_id,
        backend=runner.describe().get("backend"),
    )
    result = evaluate(
        manifest,
        runner,
        control=control,
        record_dir=args.record_dir,
        on_exists=args.on_exists,
        on_block=report,
        experimental_scoring=args.experimental_scoring,
    )
    _event(
        args.progress,
        event="finished",
        run_set_id=manifest.run_set_id,
        n_runs=result.n_runs,
        outcome=result.outcome,
    )
    return _emit(result.to_dict())


def cmd_probe(args: argparse.Namespace) -> int:
    prompt = (
        Path(args.prompt_file).read_text(encoding="utf-8")
        if args.prompt_file
        else args.prompt
    )
    if not prompt:
        raise SystemExit("probe needs --prompt or --prompt-file")

    result = probe(
        prompt,
        _build_runner(args),
        n=args.n,
        decoding=DecodingSpec(max_new_tokens=args.max_new_tokens),
    )
    return _emit(result.to_dict())


def cmd_schema(args: argparse.Namespace) -> int:
    """Print the contracts, so a caller can validate instead of guessing."""
    if args.name == "all":
        return _emit({name: doc for name, doc in SCHEMAS.items()})
    return _emit(SCHEMAS[args.name])


def cmd_reproduce(args: argparse.Namespace) -> int:
    return _emit(
        reproduce(
            args.record,
            _build_runner(args),
            record_dir=args.record_dir,
            on_exists=args.on_exists,
            experimental_scoring=args.experimental_scoring,
        )
    )


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    """The two modes a user configures, plus the stub.

    Nothing here is required: left unset, each value falls back to the
    manifest's runner block and then to the environment, so a manifest can
    travel without a URL or a key in it.
    """
    parser.add_argument(
        "--backend",
        default=None,
        choices=sorted(ALL_BACKENDS),
        help="local: hf_local or openai_compat. remote: http_api. "
        "Defaults to the manifest, then CELL_LAB_BACKEND.",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="remote /predict URL, or a local OpenAI-compatible base URL. "
        "Defaults to the manifest, then CELL_LAB_ENDPOINT_URL.",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--quantization",
        default=None,
        help="overrides the manifest, which changes the experiment and its hash",
    )
    parser.add_argument(
        "--api-key", default=None, help="defaults to CELL_LAB_ENDPOINT_TOKEN"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="seconds to wait for one generation; remote defaults to 180",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cLab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "doctor", help="check this machine: GPU, packages, HF_TOKEN, endpoint"
    )
    p.add_argument(
        "--quantization",
        default="bnb-nf4",
        help="which VRAM floor to check against. Default bnb-nf4",
    )
    p.add_argument(
        "--no-network", action="store_true", help="skip the endpoint reachability check"
    )
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser(
        "dialects", help="list the model input/output formats available"
    )
    p.set_defaults(func=cmd_dialects)

    p = sub.add_parser("presets", help="list the bundled synthetic inputs")
    p.set_defaults(func=cmd_presets)

    p = sub.add_parser("hash", help="sha256 of a file, for a manifest field")
    p.add_argument("files", type=Path, nargs="+")
    p.set_defaults(func=cmd_hash)

    p = sub.add_parser(
        "init", help="scaffold a valid manifest, and optionally smoke-test it"
    )
    p.add_argument("--perturbation", required=True, help="what is applied, e.g. a drug")
    p.add_argument("--cell-type", default="", help="free text, for the prompt")
    p.add_argument("--disease", default="", help="what the signature represents")
    p.add_argument("--smiles", default="", help="required for a small molecule")
    p.add_argument(
        "--kind", default="small_molecule", choices=["small_molecule", "crispr", "cytokine"]
    )
    p.add_argument("--genes", nargs="*", help="for a crispr or cytokine perturbation")
    p.add_argument("--context-preset", default="toy-fibroblast")
    p.add_argument("--signature-preset", default="toy-inflammatory")
    p.add_argument("--baseline-file", type=Path, default=None, help="real gene list")
    p.add_argument("--signature-up-file", type=Path, default=None)
    p.add_argument("--signature-down-file", type=Path, default=None)
    p.add_argument("--preamble-file", type=Path, default=None)
    p.add_argument("--revision", default="", help="Hugging Face revision sha")
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help=(
            "generation cap. The model never stops on its own, so this sets "
            "both the list length and the cost: about 2.1 tokens per gene and "
            "10.6 tokens/s on an L4"
        ),
    )
    p.add_argument("--max-runs", type=int, default=4)
    p.add_argument("--block-size", type=int, default=2)
    p.add_argument("--backend", default="", choices=sorted(ALL_BACKENDS) + [""])
    p.add_argument("--out-dir", type=Path, default=Path("."))
    p.add_argument("--with-control", action="store_true")
    p.add_argument(
        "--control-perturbation",
        default="",
        help="name of a second perturbation to run as the control arm",
    )
    p.add_argument(
        "--control-smiles",
        default="",
        help=(
            "SMILES of a second compound for the control arm. Builds a "
            "control that varies the perturbation instead of the cell "
            "context, which is what tests whether the model responds to the "
            "drug at all rather than reproducing the prompt"
        ),
    )
    p.add_argument(
        "--control-genes",
        nargs="*",
        help="genes for a crispr or cytokine control arm",
    )
    p.add_argument("--record-dir", type=Path, default=None)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="run it end to end on the fake backend to prove the plumbing",
    )
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("validate", help="check a manifest without running it")
    p.add_argument("manifest", type=Path)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser(
        "prompt", help="print the prompt a manifest renders, and its hash"
    )
    p.add_argument("manifest", type=Path)
    p.add_argument(
        "--no-wrap",
        action="store_true",
        help="omit the chat/turn wrapper, for a backend that adds its own",
    )
    p.set_defaults(func=cmd_prompt)

    p = sub.add_parser(
        "evaluate", help="run a manifest until run-to-run overlap settles, and record it"
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("--control", type=Path, help="manifest for the local control")
    p.add_argument("--record-dir", type=Path, default=None)
    p.add_argument(
        "--on-exists",
        default="refuse",
        choices=list(ON_EXISTS),
        help=(
            "what to do when a record for this manifest hash already exists. "
            "refuse (default) stops; replay writes beside it under replays/; "
            "overwrite replaces it"
        ),
    )
    p.add_argument(
        "--progress",
        default="text",
        choices=["text", "jsonl", "none"],
        help="jsonl emits one progress object per line on stderr, for a "
        "calling program rather than a person",
    )
    p.add_argument(
        "--experimental-scoring",
        action="store_true",
        help=(
            "also compute the reversal score R and report it beside the "
            "result. Off by default: R's sign can depend on its own scoring "
            "parameters (docs/scoring-sensitivity.md), so it never sets the "
            "outcome, the stopping point or the claim"
        ),
    )
    _add_backend_args(p)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("probe", help="run a bare prompt and show the output")
    p.add_argument("--prompt", default="")
    p.add_argument("--prompt-file", default="")
    p.add_argument("-n", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    _add_backend_args(p)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser(
        "schema", help="print the JSON contracts a caller can validate against"
    )
    p.add_argument(
        "name", nargs="?", default="all", choices=["all", *sorted(SCHEMAS)]
    )
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser("reproduce", help="re-run an existing record and compare")
    p.add_argument("record", type=Path)
    p.add_argument("--record-dir", type=Path, default=None)
    p.add_argument(
        "--on-exists",
        default="replay",
        choices=list(ON_EXISTS),
        help=(
            "a replay lands on the same hash-keyed path as the record it "
            "replays. replay (default) writes beside it under replays/; "
            "refuse stops; overwrite replaces the original"
        ),
    )
    p.add_argument(
        "--experimental-scoring",
        action="store_true",
        help=(
            "also compute the reversal score R and report it beside the "
            "result. Off by default: R's sign can depend on its own scoring "
            "parameters (docs/scoring-sensitivity.md), so it never sets the "
            "outcome, the stopping point or the claim"
        ),
    )
    _add_backend_args(p)
    p.set_defaults(func=cmd_reproduce)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except BrokenPipeError:
            pass
        return 0
    except RecordExists as exc:
        json.dump({"ok": False, "error": "record_exists", **exc.to_dict()}, sys.stdout)
        sys.stdout.write("\n")
        return 2
    except ConfigError as exc:
        json.dump({"ok": False, "error": "config", "detail": str(exc)}, sys.stdout)
        sys.stdout.write("\n")
        return 2
    except ManifestError as exc:
        json.dump({"ok": False, "error": "manifest", **exc.to_dict()}, sys.stdout)
        sys.stdout.write("\n")
        return 2
    except Exception as exc:
        json.dump(
            {"ok": False, "error": type(exc).__name__, "detail": str(exc)}, sys.stdout
        )
        sys.stdout.write("\n")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
