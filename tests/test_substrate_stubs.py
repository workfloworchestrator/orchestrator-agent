"""Tests for the vendored kagent protos and their generated gRPC stubs."""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from a2a.types import a2a_pb2

from orchestrator_agent.substrate.stubs import bootstrap_pb2, task_store_pb2

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_SCRIPT = REPO_ROOT / "scripts" / "gen_substrate_stubs.py"


def test_create_task_request_round_trips() -> None:
    request = task_store_pb2.TaskStoreServiceCreateTaskRequest(
        session_id=str(uuid4()), task=a2a_pb2.Task(id="t", context_id="c")
    )

    parsed = task_store_pb2.TaskStoreServiceCreateTaskRequest.FromString(request.SerializeToString())

    assert parsed == request
    assert parsed.task.context_id == "c"


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("format_version", id="format_version"),
        pytest.param("revision", id="revision"),
        pytest.param("config_json", id="config_json"),
        pytest.param("agent_card_json", id="agent_card_json"),
        pytest.param("sha256", id="sha256"),
    ],
)
def test_bootstrap_bundle_has_field(field: str) -> None:
    assert field in bootstrap_pb2.BootstrapBundle.DESCRIPTOR.fields_by_name


def test_task_store_reuses_the_descriptor_the_a2a_sdk_registered() -> None:
    dependency_names = [dependency.name for dependency in task_store_pb2.DESCRIPTOR.dependencies]
    task_field = task_store_pb2.TaskStoreServiceCreateTaskRequest.DESCRIPTOR.fields_by_name["task"]

    assert a2a_pb2.DESCRIPTOR.name in dependency_names
    assert task_field.message_type is a2a_pb2.Task.DESCRIPTOR


def test_committed_stubs_match_a_fresh_generation() -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(GEN_SCRIPT), "--check"], capture_output=True, text=True, cwd=REPO_ROOT, check=False
    )

    assert result.returncode == 0, result.stdout + result.stderr
