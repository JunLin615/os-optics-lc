# /// script
# requires-python = ">=3.11"
# dependencies = ["packaging"]
# ///
"""Build a development wheel of os-optics-lc, on its own or with a selected os-optics source.

    uv run scripts/dev_wheel.py --out DIR [--revision REV | --working-tree] [--version V]
                                [--engine PATH|REV | --sources FILE] [--venv DIR [--python VERSION]]

Without ``--engine`` or ``--sources`` only os-optics-lc is built and os-optics is not needed. ``--engine`` takes an
os-optics checkout (as it stands, local edits included) or a full commit id, branch or tag of the public repository.
``--sources`` takes a JSON file with ``commits`` and optionally ``builds`` by package name, such as the one this script
writes; the os-optics it names is used (a build by its SHA-256, its path relative to the file's folder), and the
os-optics-lc it names unless ``--revision`` or ``--working-tree`` says otherwise. A source that is missing or changed is
an error: a published os-optics never replaces it.

Everything is built from a copy, so no tracked file changes. A development wheel has the version its source states plus
``+git.<commit>`` (and ``.d<tree>`` with local edits). When the ``engine`` extra does not admit the selected os-optics,
the copy requires exactly that version instead and the record says so; ``pyproject.toml`` keeps the released range.

``--venv`` creates (or replaces) an environment with the wheels and the ``test`` extra. Prints one JSON document with
the commits and wheels used and writes it to ``DIR/os-optics-lc.build.json``. A run that fails removes the record of an
earlier run there, unless that record is its own ``--sources`` file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parent.parent
LC, ENGINE = "os-optics-lc", "os-optics"
REPOS = {name: f"https://github.com/JunLin615/{name}.git" for name in (LC, ENGINE)}
VERSION_FILES = {LC: "src/os_optics_lc/_version.py", ENGINE: "src/os_optics/_version.py"}
VERSION_LINE = re.compile(r'^__version__ = "([^"]+)"', re.M)


class DevWheelError(Exception):
    pass


def run(*args, env: dict[str, str] | None = None) -> str:
    try:
        done = subprocess.run([str(a) for a in args], env={**os.environ, **(env or {})}, capture_output=True,
                              text=True, encoding="utf-8")
    except FileNotFoundError:
        raise DevWheelError(f"{args[0]} is not installed") from None
    if done.returncode:
        raise DevWheelError(f"{' '.join(map(str, args))} failed:\n{(done.stderr or done.stdout)[-3000:].strip()}")
    return done.stdout.strip()


# ----------------------------------------------------------------------------------------------- source selection
# A selected source is its record (the `commits` entry of the output) and the repository that has its objects.

def working_tree(path: Path, scratch: Path) -> tuple[str, dict[str, str]]:
    """The git tree id of the files in a checkout (untracked ones too, ignored ones not) and the environment that
    reads it. The index and the new objects stay in ``scratch``: the checkout is not written to."""
    objects = Path(tempfile.mkdtemp(dir=scratch))
    env = {"GIT_INDEX_FILE": str(objects / "index"), "GIT_OBJECT_DIRECTORY": str(objects),
           "GIT_ALTERNATE_OBJECT_DIRECTORIES":
               run("git", "-C", path, "rev-parse", "--path-format=absolute", "--git-path", "objects")}
    run("git", "-C", path, "read-tree", "HEAD", env=env)
    run("git", "-C", path, "add", "--all", ":/", env=env)
    return run("git", "-C", path, "write-tree", env=env), env


def from_checkout(name: str, path: Path, scratch: Path) -> tuple[dict, Path]:
    path = Path(run("git", "-C", path, "rev-parse", "--show-toplevel"))
    record = {"repo": REPOS[name], "commit": run("git", "-C", path, "rev-parse", "HEAD"), "from": "checkout",
              "path": str(path)}
    tree, env = working_tree(path, scratch)
    edits = run("git", "-C", path, "diff", "--name-only", "--no-renames", "-z", "HEAD", tree, env=env)
    if edits:
        record |= {"tree": tree, "local_edits": edits.strip("\0").split("\0")}
    return record, path


def from_revision(name: str, path: Path, revision: str) -> tuple[dict, Path]:
    try:
        commit = run("git", "-C", path, "rev-parse", "--verify", "--quiet", "--end-of-options",
                     f"{revision}^{{commit}}")
    except DevWheelError:
        raise DevWheelError(f"{path} has no commit {revision} for {name}") from None
    return {"repo": REPOS[name], "commit": commit, "from": revision, "path": str(path)}, path


def from_remote(name: str, repo: str, revision: str, scratch: Path) -> tuple[dict, Path]:
    clone = scratch / f"{name}.git"
    run("git", "init", "--quiet", "--bare", clone)
    try:
        run("git", "-C", clone, "fetch", "--quiet", "--depth=1", "--end-of-options", repo, revision)
    except DevWheelError as exc:
        raise DevWheelError(f"{name}: {revision!r} is neither a local checkout nor a full commit id, branch or tag of "
                            f"{repo}\n{exc}") from None
    commit = run("git", "-C", clone, "rev-parse", "FETCH_HEAD^{commit}")
    return {"repo": repo, "commit": commit, "from": revision}, clone


def from_sources(name: str, sources: dict, scratch: Path) -> tuple[dict, Path]:
    """The source a sources file names: its commit, or the checkout's files when it lists local edits."""
    entry = sources["commits"].get(name)
    if entry is None:
        raise DevWheelError(f"the sources file names no commit of {name}")
    entry = {"commit": entry} if isinstance(entry, str) else dict(entry)
    commit, repo, path = entry.get("commit"), entry.get("repo") or REPOS[name], entry.get("path")
    if not re.fullmatch(r"[0-9a-f]{40}", str(commit)):
        raise DevWheelError(f"the sources file gives {name} no full commit id: {commit!r}")
    if entry.get("local_edits"):
        if not path or not Path(path).is_dir():
            raise DevWheelError(f"{name} was selected with local edits, but its checkout is not there: {path}")
        now, where = from_checkout(name, Path(path), scratch)
        if (now["commit"], now.get("tree")) != (commit, entry.get("tree")):
            raise DevWheelError(f"the checkout of {name} changed since it was selected: {path}")
        return now | {"repo": repo}, where
    record, where = (from_revision(name, Path(path), commit) if path else from_remote(name, repo, commit, scratch))
    return record | {"repo": repo, "from": entry.get("from", commit)}, where


def read_sources(file: Path) -> dict:
    try:
        sources = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DevWheelError(f"cannot read the sources file {file}: {exc}") from None
    parts = {key: sources.get(key) or {} for key in ("commits", "builds")} if isinstance(sources, dict) else {}
    if not parts or not all(isinstance(part, dict) for part in parts.values()):
        raise DevWheelError(f"{file} is not a sources file")
    return parts


# ----------------------------------------------------------------------------------------------- building

def stage(name: str, record: dict, repo: Path, scratch: Path) -> Path:
    """A copy of the selected files."""
    treeish, env = record["commit"], {}
    if record.get("local_edits"):
        treeish, env = working_tree(repo, scratch)
        if treeish != record["tree"]:
            raise DevWheelError(f"the checkout of {name} changed during the build: {repo}")
    folder = scratch / name
    run("git", "-C", repo, "archive", "--format=tar", "-o", scratch / f"{name}.tar", treeish, env=env)
    with tarfile.open(scratch / f"{name}.tar") as archive:
        archive.extractall(folder, filter="data")
    return folder


def set_version(name: str, folder: Path, record: dict, version: str | None = None) -> str:
    """Write the development version (or ``version``) into the copy."""
    file = folder / VERSION_FILES[name]
    text = file.read_text(encoding="utf-8") if file.is_file() else ""
    if len(stated := VERSION_LINE.findall(text)) != 1:
        raise DevWheelError(f"commit {record['commit']} is no {name} source: {VERSION_FILES[name]} does not state one "
                            "version")
    if version is None:
        version = f"{stated[0]}+git.{record['commit'][:7]}"
        if record.get("local_edits"):
            version += f".d{record['tree'][:7]}"
    try:
        version = str(Version(version))  # the form wheels and installers use
    except InvalidVersion as exc:
        raise DevWheelError(f"{name}: {exc}") from None
    file.write_text(VERSION_LINE.sub(f'__version__ = "{version}"', text), encoding="utf-8")
    return version


def require_engine(folder: Path, version: str) -> dict[str, str]:
    """Make the ``engine`` extra of the copy admit os-optics ``version``: unchanged when it does already."""
    file = folder / "pyproject.toml"
    text = file.read_text(encoding="utf-8")
    declared = [r for r in tomllib.loads(text)["project"]["optional-dependencies"]["engine"]
                if Requirement(r).name == ENGINE]
    if len(declared) != 1 or text.count(f'"{declared[0]}"') != 1:
        raise DevWheelError(f"pyproject.toml does not state one {ENGINE} requirement in the engine extra")
    built = declared[0]
    if not Requirement(built).specifier.contains(version, prereleases=True):
        built = f"{ENGINE}=={version}"
        file.write_text(text.replace(f'"{declared[0]}"', f'"{built}"'), encoding="utf-8")
    return {"declared": declared[0], "built": built}


def wheel_record(name: str, wheel: Path, commit: str) -> dict:
    with zipfile.ZipFile(wheel) as archive:
        metadata = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        fields = BytesParser().parsebytes(archive.read(metadata[0])) if metadata else {}
    if fields.get("Name") != name:
        raise DevWheelError(f"{wheel} is not a wheel of {name}")
    return {"commit": commit, "version": fields["Version"], "wheel": wheel.name,
            "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(), "path": str(wheel)}


def build(name: str, folder: Path, version: str, record: dict, repo: Path, out: Path) -> dict:
    epoch = run("git", "-C", repo, "log", "-1", "--format=%ct", record["commit"])
    run("uv", "build", "--wheel", "--out-dir", folder / "dev-wheel", folder, env={"SOURCE_DATE_EPOCH": epoch})
    wheel, = (folder / "dev-wheel").glob("*.whl")
    built = wheel_record(name, wheel, record["commit"])
    if built["version"] != version:
        raise DevWheelError(f"the wheel of {name} has version {built['version']}, not {version}")
    shutil.copyfile(wheel, out / wheel.name)
    return built | {"path": str(out / wheel.name)}


def given_wheel(name: str, sources: dict, folder: Path) -> tuple[dict, dict] | None:
    """The wheel a sources file in ``folder`` names for ``name``, checked, or None when it names none."""
    entry = sources["builds"].get(name) or {}
    if not entry.get("path"):
        return None
    wheel = Path(os.path.abspath(folder / entry["path"]))
    if not wheel.is_file():
        raise DevWheelError(f"the wheel of {name} in the sources file is not there: {wheel}")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != entry.get("sha256"):
        raise DevWheelError(f"{wheel} has SHA-256 {digest}, the sources file says {entry.get('sha256')}")
    built = wheel_record(name, wheel, entry.get("commit"))
    source = sources["commits"].get(name) or {}
    source = {"commit": source} if isinstance(source, str) else dict(source) or {"commit": entry.get("commit")}
    if (not entry.get("commit") or source.get("commit") != entry["commit"]
            or built["version"] != entry.get("version", built["version"])):
        raise DevWheelError(f"the sources file does not agree with itself about the commit or version of {name}")
    return source, built


def create_venv(folder: Path, python: str | None, builds: dict) -> None:
    extras = "engine,test" if ENGINE in builds else "test"
    wheels = [f"{LC}[{extras}] @ {Path(builds[LC]['path']).as_uri()}"]
    wheels += [f"{ENGINE} @ {Path(builds[ENGINE]['path']).as_uri()}"] if ENGINE in builds else []
    again = ["--clear"] if (folder / "pyvenv.cfg").is_file() else []  # uv refuses any other folder that is not empty
    run("uv", "venv", "--quiet", *again, *(["--python", python] if python else []), folder)
    run("uv", "pip", "install", "--quiet", "--python", folder, *wheels)
    run("uv", "pip", "check", "--python", folder)


def dev_wheel(args: argparse.Namespace, scratch: Path) -> dict:
    sources = read_sources(args.sources) if args.sources else None
    out = args.out.absolute()
    commits, builds, requirement = {}, {}, None

    # The sources first: one that is missing stops the run before anything is built.
    if args.revision:
        source = from_revision(LC, ROOT, args.revision)
    elif sources and LC in sources["commits"] and not args.working_tree:
        source = from_sources(LC, sources, scratch)
    else:
        source = from_checkout(LC, ROOT, scratch)
    engine_wheel = given_wheel(ENGINE, sources, args.sources.parent) if sources else None
    engine = None
    if sources and not engine_wheel:
        engine = from_sources(ENGINE, sources, scratch)
    elif args.engine:
        path = Path(args.engine).expanduser()
        engine = (from_checkout(ENGINE, path, scratch) if path.is_dir()
                  else from_remote(ENGINE, REPOS[ENGINE], args.engine, scratch))

    out.mkdir(parents=True, exist_ok=True)
    folder = stage(LC, *source, scratch)
    if engine:
        engine_folder = stage(ENGINE, *engine, scratch)
        version = set_version(ENGINE, engine_folder, engine[0])
        engine_wheel = engine[0], build(ENGINE, engine_folder, version, *engine, out)
    if engine_wheel:
        commits[ENGINE], builds[ENGINE] = engine_wheel
        requirement = require_engine(folder, builds[ENGINE]["version"])
    version = set_version(LC, folder, source[0], args.version)
    commits[LC], builds[LC] = source[0], build(LC, folder, version, *source, out)
    if requirement:
        builds[LC]["requirement"] = requirement
    if args.venv:
        create_venv(args.venv.absolute(), args.python, builds)
    return {"commits": commits, "builds": builds}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, metavar="DIR", help="where the wheels and the record go")
    own = parser.add_mutually_exclusive_group()
    own.add_argument("--revision", metavar="REV", help="build this commit of os-optics-lc")
    own.add_argument("--working-tree", action="store_true", help="build this checkout as it stands (the default)")
    parser.add_argument("--version", metavar="V", help="the whole version of the os-optics-lc wheel")
    other = parser.add_mutually_exclusive_group()
    other.add_argument("--engine", metavar="PATH|REV", help="os-optics: a checkout, or a public commit, branch or tag")
    other.add_argument("--sources", type=Path, metavar="FILE", help="take the sources from this JSON file")
    parser.add_argument("--venv", type=Path, metavar="DIR",
                        help="also create, or replace, an environment with the wheels")
    parser.add_argument("--python", metavar="VERSION", help="the Python of --venv")
    args = parser.parse_args(argv)
    record = args.out / f"{LC}.build.json"
    try:
        if not (args.sources and args.sources.resolve() == record.resolve()):
            record.unlink(missing_ok=True)  # a run that fails leaves no earlier record
        with tempfile.TemporaryDirectory(prefix="os-optics-lc-dev-") as scratch:
            text = json.dumps(dev_wheel(args, Path(scratch)), indent=1)
        record.write_text(text + "\n", encoding="utf-8")
    except DevWheelError as exc:
        print(f"dev_wheel: {exc}", file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
