"""Validate a user-approved specification and publish a local Antigravity handoff."""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AfterValidator, Field, ValidationError, model_validator

from .config import JarvisError
from .tool_schema import Strict, ToolError, strict_json


MAX_JSON = 64 * 1024


def one_line(value):
    if value.strip() != value or not value or any(not char.isprintable() for char in value):
        raise ValueError("Use a nonempty line of visible text without leading or trailing spaces.")
    return value


def project_relative(value):
    path = PurePosixPath(value)
    if (not path.parts or path.is_absolute() or str(path) != value or ".." in path.parts or
            any(part.startswith(".") or part.endswith((".", " ")) or
                re.search(r'[:\\<>|?*"]|[\x00-\x1f]', part) or
                re.fullmatch(r"(?:CON|AUX|NUL|PRN|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", part, re.I)
                for part in path.parts)):
        raise ValueError("Use a project-relative Windows-safe path with forward slashes.")
    return value


Line = Annotated[str, Field(min_length=1, max_length=440), AfterValidator(one_line)]
ScopePath = Annotated[str, Field(min_length=1, max_length=220), AfterValidator(project_relative)]


class Criterion(Strict):
    id: Annotated[str, Field(pattern=r"^AC-[1-9][0-9]{0,2}$")]
    check: Line
    expected: Line


class Spec(Strict):
    title: Annotated[str, Field(min_length=4, max_length=100), AfterValidator(one_line)]
    objective: Line
    target_ref: Line
    requirements: list[Line] = Field(min_length=1, max_length=16)
    edit_scope: list[ScopePath] = Field(min_length=1, max_length=20)
    exclusions: list[Line] = Field(default_factory=list, max_length=16)
    acceptance: list[Criterion] = Field(min_length=1, max_length=16)
    open_decisions: list[Line] = Field(default_factory=list, max_length=16)
    approved_inputs: list[ScopePath] = Field(default_factory=list, max_length=20)
    expected_output: Line

    @model_validator(mode="after")
    def unique_values(self):
        for items in ([criterion.id for criterion in self.acceptance], self.approved_inputs, self.edit_scope):
            if len(set(map(str.casefold, items))) != len(items):
                raise ValueError("Acceptance IDs, approved paths and edit paths must each be unique.")
        return self


class InputReference(Strict):
    path: ScopePath
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Manifest(Strict):
    version: Literal[1]
    target: Literal["antigravity"]
    state: Literal["prepared"]
    execution: Literal["manual-review"]
    job_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    project: Line
    specification_file: Literal["spec.md"]
    specification_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    specification: Spec
    approved_references: list[InputReference] = Field(max_length=20)


def read_schema(path, schema):
    try:
        with Path(path).open("rb") as stream:
            data = stream.read(MAX_JSON + 1)
        if len(data) > MAX_JSON:
            raise JarvisError("Specification JSON exceeds 64 KiB.")
        return schema.model_validate(strict_json(data.decode("utf-8-sig")))
    except ValidationError as exc:
        errors = [".".join(map(str, item["loc"])) + " — " + item["msg"]
                  for item in exc.errors(include_input=False, include_context=False, include_url=False)]
        raise JarvisError("Invalid specification. " + " ".join(errors)) from None
    except (ToolError, UnicodeError) as exc:
        raise JarvisError("Use strict UTF-8 JSON with unique keys.") from exc


def scoped(root, relative):
    candidate = root / relative
    if candidate.resolve() != candidate:
        raise JarvisError(f"Use a direct project path for {relative}.")
    return candidate


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint_inputs(root, spec):
    references = []
    for relative in spec.edit_scope:
        scoped(root, relative)
    for relative in spec.approved_inputs:
        path = scoped(root, relative)
        if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
            raise JarvisError(f"Approved input {relative} must be an existing project file of at most 16 MiB.")
        references.append(InputReference(path=relative, sha256=digest(path)))
    return references


def markdown(project, spec):
    def literal(value):
        # Keep headings, links and embedded markup in the template's control.
        return re.sub(r"([\\\x60*_{}\[\]<>#|])", r"\\\1", value)

    sections = [
        f"# {literal(spec.title)}", f"Project **{literal(project)}** · target ref **{literal(spec.target_ref)}**",
        f"## Objective\n\n{literal(spec.objective)}",
    ]
    for heading, values in (("Requirements", spec.requirements), ("Allowed edit scope", spec.edit_scope),
                            ("Exclusions", spec.exclusions)):
        sections.append(f"## {heading}\n\n" + ("\n".join(f"- {literal(value)}" for value in values) or "None listed."))
    criteria = [f"- **{item.id}** — {literal(item.check)}\n  Expected result — {literal(item.expected)}"
                for item in spec.acceptance]
    sections.append("## Acceptance criteria\n\n" + "\n".join(criteria))
    for heading, values in (("Open decisions", spec.open_decisions), ("Approved input references", spec.approved_inputs)):
        sections.append(f"## {heading}\n\n" + ("\n".join(f"- {literal(value)}" for value in values) or "None listed."))
    sections.append(f"## Expected output\n\n{literal(spec.expected_output)}")
    return "\n\n".join(sections) + "\n"


def export_spec(config, source):
    spec = read_schema(source, Spec)
    root = config.config_dir.resolve()
    references = fingerprint_inputs(root, spec)
    folder = scoped(root, "docs/specs")
    content = markdown(config.project, spec).encode("utf-8")
    job_id = uuid4().hex
    manifest = Manifest(version=1, target="antigravity", state="prepared", execution="manual-review",
                        job_id=job_id, project=config.project, specification_file="spec.md", specification=spec,
                        specification_sha256=hashlib.sha256(content).hexdigest(), approved_references=references)
    folder.mkdir(parents=True, exist_ok=True)
    published = folder / job_id
    with TemporaryDirectory(prefix=".prepare-", dir=folder) as stage:
        bundle = Path(stage) / job_id
        bundle.mkdir()
        (bundle / "spec.md").write_bytes(content)
        (bundle / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        validate_export(config, bundle)
        bundle.rename(published)
    return published


def validate_export(config, bundle):
    bundle = Path(bundle)
    manifest = read_schema(bundle / "manifest.json", Manifest)
    spec = manifest.specification
    if manifest.project != config.project or bundle.name != manifest.job_id:
        raise JarvisError("This bundle does not match the active project and job ID.")
    expected = markdown(config.project, spec).encode("utf-8")
    spec_path = bundle / manifest.specification_file
    if (hashlib.sha256(expected).hexdigest() != manifest.specification_sha256 or
            spec_path.stat().st_size != len(expected) or spec_path.read_bytes() != expected):
        raise JarvisError("The Markdown specification does not match the manifest.")
    if fingerprint_inputs(config.config_dir.resolve(), spec) != manifest.approved_references:
        raise JarvisError("An approved input changed. Review it and prepare a new export.")
    return manifest
