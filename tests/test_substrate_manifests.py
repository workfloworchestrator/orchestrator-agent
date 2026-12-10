# Copyright 2019-2026 SURF, GÉANT.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The kagent Harness manifests and the CI job that publishes the image they pin."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
HARNESS_PATH = ROOT / "deploy" / "kagent" / "harness.yaml"
AGENT_PATH = ROOT / "deploy" / "kagent" / "agent.example.yaml"
DOCKERFILE_PATH = ROOT / "Dockerfile"
CI_PATH = ROOT / ".github" / "workflows" / "ci.yml"

IMAGE_PLACEHOLDER = "@sha256:REPLACE_WITH_DIGEST"
# kagent's Harness CRD pattern for workload.image
PINNED_IMAGE = re.compile(r"^[^\s@]+@sha256:[a-f0-9]{64}$")
SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
# The summary step's `sed "s|PATTERN|REPLACEMENT|" FILE`
SED_SUBSTITUTION = re.compile(r'sed "s\|(?P<pattern>[^|]*)\|(?P<replacement>[^|]*)\|" (?P<file>\S+)')


def _load(path: Path) -> dict[str, Any]:
    documents = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
    assert len(documents) == 1, f"{path.name} holds {len(documents)} documents, expected one"
    return documents[0]


@pytest.fixture(scope="module")
def harness() -> dict[str, Any]:
    return _load(HARNESS_PATH)


@pytest.fixture(scope="module")
def agent() -> dict[str, Any]:
    return _load(AGENT_PATH)


@pytest.fixture(scope="module")
def ci() -> dict[str, Any]:
    return _load(CI_PATH)


def _env(harness: dict[str, Any]) -> dict[str, str]:
    return {entry["name"]: entry["value"] for entry in harness["spec"].get("env", [])}


def _dockerfile_command() -> list[str]:
    commands = re.findall(r"^CMD (\[.*\])\s*$", DOCKERFILE_PATH.read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert len(commands) == 1, "the Dockerfile must have exactly one exec-form CMD"
    return json.loads(commands[0])


@pytest.mark.parametrize(
    ("document", "api_version", "kind"),
    [
        pytest.param("harness", "api.kagent.dev/v1alpha3", "Harness", id="harness"),
        pytest.param("agent", "api.kagent.dev/v1alpha3", "Agent", id="agent"),
    ],
)
def test_manifest_is_a_kagent_resource(
    request: pytest.FixtureRequest, document: str, api_version: str, kind: str
) -> None:
    manifest = request.getfixturevalue(document)

    assert (manifest["apiVersion"], manifest["kind"]) == (api_version, kind)


def test_harness_is_a_byo_runtime(harness: dict[str, Any]) -> None:
    runtimes = {"kagent", "codex", "claude", "byo"} & harness["spec"].keys()

    assert runtimes == {"byo"}


def test_harness_image_is_the_placeholder_or_a_pinned_digest(harness: dict[str, Any]) -> None:
    image = harness["spec"]["workload"]["image"]

    assert IMAGE_PLACEHOLDER in image or PINNED_IMAGE.fullmatch(image)


def test_harness_command_is_the_dockerfile_command(harness: dict[str, Any]) -> None:
    assert harness["spec"]["workload"]["command"] == _dockerfile_command()


def test_harness_env_switches_substrate_mode_on(harness: dict[str, Any]) -> None:
    assert _env(harness)["AGENT_MODE"] == "substrate"


@pytest.mark.parametrize("word", [pytest.param(word, id=word.lower()) for word in SECRET_WORDS])
def test_harness_env_holds_no_secret(harness: dict[str, Any], word: str) -> None:
    assert [name for name in _env(harness) if word in name.upper()] == []


def test_harness_env_does_not_set_the_database(harness: dict[str, Any]) -> None:
    # Substrate mode has no database; an empty DATABASE_URI is rejected by orchestrator-core's settings on import
    assert "DATABASE_URI" not in _env(harness)


def test_harness_env_values_are_literal_strings(harness: dict[str, Any]) -> None:
    assert all(isinstance(value, str) for value in _env(harness).values())


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(("workerPoolRef", "name"), id="worker-pool"),
        pytest.param(("snapshotPolicy", "location"), id="snapshot-location"),
    ],
)
def test_harness_substrate_policy_is_set(harness: dict[str, Any], path: tuple[str, str]) -> None:
    section, field = path

    assert harness["spec"]["substrate"][section][field]


def test_agent_selects_the_harness(harness: dict[str, Any], agent: dict[str, Any]) -> None:
    assert agent["spec"]["harnessRef"]["name"] == harness["metadata"]["name"]


def test_agent_has_an_inline_template(agent: dict[str, Any]) -> None:
    assert agent["spec"]["template"]["inline"]["description"]


def test_agent_and_harness_share_a_namespace(harness: dict[str, Any], agent: dict[str, Any]) -> None:
    assert agent["metadata"]["namespace"] == harness["metadata"]["namespace"]


def _deploy_steps(ci: dict[str, Any]) -> list[dict[str, Any]]:
    return ci["jobs"]["deploy"]["steps"]


def test_ci_deploy_matrix_has_the_substrate_variant(ci: dict[str, Any]) -> None:
    variants = {entry["variant"]: entry for entry in ci["jobs"]["deploy"]["strategy"]["matrix"]["include"]}

    assert (variants["substrate"]["extra_args"], variants["substrate"]["suffix"]) == ("--extra substrate", "-substrate")


def test_ci_push_step_has_the_id_the_summary_reads(ci: dict[str, Any]) -> None:
    pushes = [step for step in _deploy_steps(ci) if step.get("uses", "").startswith("docker/build-push-action")]

    assert [step.get("id") for step in pushes] == ["push"]


def test_ci_summary_step_runs_only_for_the_substrate_variant(ci: dict[str, Any]) -> None:
    summaries = [step for step in _deploy_steps(ci) if "GITHUB_STEP_SUMMARY" in step.get("run", "")]

    assert [step.get("if") for step in summaries] == ["matrix.variant == 'substrate'"]


def test_ci_summary_fills_in_the_placeholder_the_manifest_holds(ci: dict[str, Any], harness: dict[str, Any]) -> None:
    """The sed pattern is the manifest's image string, so renaming the placeholder in one place only fails here."""
    (summary,) = [step for step in _deploy_steps(ci) if "GITHUB_STEP_SUMMARY" in step.get("run", "")]
    image = harness["spec"]["workload"]["image"]

    (substitution,) = SED_SUBSTITUTION.finditer(summary["run"])

    assert IMAGE_PLACEHOLDER in image
    assert (substitution["pattern"], substitution["replacement"], substitution["file"]) == (
        image,
        "${image}",
        "deploy/kagent/harness.yaml",
    )


@pytest.mark.parametrize(
    "needle",
    [
        pytest.param("steps.push.outputs.digest", id="digest"),
        pytest.param("deploy/kagent/harness.yaml", id="manifest"),
        pytest.param("REPLACE_WITH_DIGEST", id="placeholder"),
        pytest.param("env.REGISTRY", id="registry"),
        pytest.param("env.IMAGE_NAME", id="image-name"),
    ],
)
def test_ci_summary_step_builds_the_manifest_from_the_push(ci: dict[str, Any], needle: str) -> None:
    (summary,) = [step for step in _deploy_steps(ci) if "GITHUB_STEP_SUMMARY" in step.get("run", "")]

    assert needle in json.dumps(summary)
