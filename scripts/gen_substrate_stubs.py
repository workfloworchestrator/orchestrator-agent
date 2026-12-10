"""Generate the substrate gRPC stubs from the vendored kagent protos.

The protos under ``src/orchestrator_agent/substrate/stubs/proto`` are copies of kagent's private runtime API
(its Python package ``kagent-proto`` is unpublished). ``a2a.proto`` from the same kagent commit is vendored under
``scripts/proto_include`` as an include path only: generation is offline and reproducible, and it is never packaged.

The generated ``task_store_pb2`` must not define a second copy of the ``lf.a2a.v1`` messages. It names its dependency
``a2a.proto``, the file name the a2a-sdk registers in the default descriptor pool, and imports the SDK's module for it
(``a2a.types.a2a_pb2``) instead of a stub of its own.

Usage::

    uv run python scripts/gen_substrate_stubs.py           # regenerate the committed stubs
    uv run python scripts/gen_substrate_stubs.py --check   # fail with a diff if the committed stubs are stale
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
import tempfile
from collections.abc import Iterable, Sequence
from functools import reduce
from itertools import chain
from pathlib import Path

import google.api.annotations_pb2 as _googleapis_marker
import grpc_tools
from grpc_tools import protoc

REPO_ROOT = Path(__file__).resolve().parent.parent
STUBS_DIR = REPO_ROOT / "src" / "orchestrator_agent" / "substrate" / "stubs"
PROTO_ROOT = STUBS_DIR / "proto"
A2A_INCLUDE = REPO_ROOT / "scripts" / "proto_include"
PROTO_FILES = ("kagent/runtime/v1/task_store.proto", "kagent/runtime/v1/bootstrap.proto")
STUBS_PACKAGE = "orchestrator_agent.substrate.stubs"
GENERATED_SUFFIXES = ("_pb2.py", "_pb2.pyi", "_pb2_grpc.py")

# The generated code imports its siblings and ``a2a.proto`` by the protoc-relative module path; point them at the
# package the stubs live in and at the a2a-sdk's registration of ``a2a.proto``.
_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^from kagent\.runtime\.v1 import (\w+_pb2) as ", re.MULTILINE),
        rf"from {STUBS_PACKAGE} import \1 as ",
    ),
    (re.compile(r"^import a2a_pb2 as ", re.MULTILINE), "from a2a.types import a2a_pb2 as "),
)


def _include_paths() -> list[Path]:
    """Proto roots: the vendored kagent protos, a2a.proto, protoc's well-known types and googleapis' protos."""
    well_known = Path(grpc_tools.__file__).parent / "_proto"
    googleapis = Path(_googleapis_marker.__file__).parents[2]  # site-packages; ships google/api/*.proto
    return [PROTO_ROOT, A2A_INCLUDE, well_known, googleapis]


def _rewrite(text: str) -> str:
    return reduce(lambda current, rewrite: rewrite[0].sub(rewrite[1], current), _REWRITES, text)


def _write_rewritten(source: Path, target: Path) -> Path:
    target.write_text(_rewrite(source.read_text()))
    return target


def generate(out_dir: Path) -> list[Path]:
    """Run protoc over the vendored protos and write the post-processed stubs flat into ``out_dir``."""
    with tempfile.TemporaryDirectory() as raw:
        raw_dir = Path(raw)
        args = [
            "protoc",
            *(f"-I{path}" for path in _include_paths()),
            f"--python_out={raw_dir}",
            f"--pyi_out={raw_dir}",
            f"--grpc_python_out={raw_dir}",
            *PROTO_FILES,
        ]
        if (code := protoc.main(args)) != 0:
            raise RuntimeError(f"protoc failed with exit code {code}")
        out_dir.mkdir(parents=True, exist_ok=True)
        generated = sorted(path for path in raw_dir.rglob("*") if path.name.endswith(GENERATED_SUFFIXES))
        return [_write_rewritten(source, out_dir / source.name) for source in generated]


def _committed() -> dict[str, str]:
    return {
        path.name: path.read_text() for path in sorted(STUBS_DIR.iterdir()) if path.name.endswith(GENERATED_SUFFIXES)
    }


def _diff(committed: dict[str, str], fresh: dict[str, str]) -> Iterable[str]:
    return chain.from_iterable(
        difflib.unified_diff(
            committed.get(name, "").splitlines(keepends=True),
            fresh.get(name, "").splitlines(keepends=True),
            fromfile=f"committed/{name}",
            tofile=f"generated/{name}",
        )
        for name in sorted(committed.keys() | fresh.keys())
    )


def check() -> int:
    """Regenerate into a temp dir and compare with the committed stubs."""
    with tempfile.TemporaryDirectory() as raw:
        fresh = {path.name: path.read_text() for path in generate(Path(raw))}
    if (diff := "".join(_diff(_committed(), fresh))) == "":
        return 0
    sys.stdout.write(diff)
    sys.stderr.write("Committed substrate stubs are stale: run `uv run python scripts/gen_substrate_stubs.py`.\n")
    return 1


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="diff a fresh generation against the committed stubs")
    options = parser.parse_args(argv)
    if options.check:
        return check()
    written = generate(STUBS_DIR)
    sys.stdout.write("".join(f"wrote {path.relative_to(REPO_ROOT)}\n" for path in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
