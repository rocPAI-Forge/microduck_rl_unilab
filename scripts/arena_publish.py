"""Publish an exported policy to the Hugging Face Hub and, optionally, enter it in Microduck Arena.

Two destinations; give either or both:

- ``--policy-id <stem>-<servo>-<trainer>-vN`` archives the ONNX in the collection
  (``alexhegit/microduck-policies``) as ``policies/<id>/<id>.onnx`` and updates its
  ``manifest.json`` and README index in the same commit. An ID never changes weights:
  a new export takes the next ``vN``.
- ``--repo <user>/<name>`` writes a one-policy repo: ``policy.onnx``, a ``manifest.json``
  the Arena checks (61 observations, 14 actions, robot ``microduck``) and a README,
  plus ``timeline.json`` for a stage event. A repo whose README points to the collection
  is a mirror: it is only rewritten together with ``--policy-id``, and keeps that pointer.

``--enter`` POSTs to the Arena's ``/api/events/<event>/submit``, pinned to the commit just
published. It enters the collection's file when ``--policy-id`` is given, else the
one-policy repo. A stage timeline is read from a repo's root, so ``--timeline`` needs
``--repo`` and enters that. ``--dry-run`` prints the plan and writes nothing.

The token is the one ``hf auth login`` stored (or ``HF_TOKEN``); it is sent to
the Arena only as the Bearer header microduck-challenges' ``publish --enter`` sends.

    uv run --no-sync scripts/arena_publish.py examples/dense_sprint/deploy/policy.onnx \
        --policy-id sprint-race-straight-xl330-unilab-v3 --event sprint-2m --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

import requests
from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

ARENA = "https://pollen-robotics-microduck-arena.hf.space"
REPO_URL = "https://github.com/rocPAI-Forge/microduck_rl_unilab"
COLLECTION = "alexhegit/microduck-policies"
POLICY_ID = re.compile(r"(?P<stem>[a-z0-9]+(?:-[a-z0-9]+)*)-(?P<servo>xl330|hd1910)-(?P<trainer>[a-z0-9]+)-v(?P<version>[1-9]\d*)")
INDEX_START, INDEX_END = "<!-- index:start -->", "<!-- index:end -->"


def trained_in(servo: str) -> str:
    """Where a policy of this servo comes from. The HD1910 repo is private, so it gets no link."""
    if servo == "hd1910":
        return "microduck_ft_unilab (UniLab, MuJoCo)"
    return f"[microduck_rl_unilab]({REPO_URL}) (UniLab, MuJoCo)"


def manifest(name: str, description: str, event: str, kind: str, accessories: list[str] | None = None,
             servo: str = "xl330") -> dict:
    return {
        "schema_version": 2,
        "model_api": 1,
        "obs_len": 61,
        "action_len": 14,
        "robot": {
            "model": "microduck",
            "hw_rev": 1,
            "servos": servo,
            "control_hz": 50,
            "accessories": list(accessories or []),
        },
        "name": name,
        "kind": kind,
        "entry_pose": "standing",
        "description": description,
        "arena": {"event": event},
        "training": {"method": "PPO (rsl_rl) on MuJoCo with UniLab",
                     "source": "microduck_ft_unilab" if servo == "hd1910" else REPO_URL},
    }


def readme(name: str, description: str, event: str, servo: str = "xl330", policy_id: str | None = None,
           collection: str = COLLECTION) -> str:
    mirror = ""
    if policy_id:
        url = f"https://huggingface.co/{collection}/tree/main/policies/{policy_id}"
        mirror = (f"> **Mirror.** The maintained copy of this policy is [`{policy_id}`]({url}) "
                  f"in [{collection}](https://huggingface.co/{collection}).\n\n")
    return (
        "---\nlicense: apache-2.0\ntags:\n- microduck-policy\n- robotics\n- onnx\n---\n\n"
        f"{mirror}# {name}\n\n{description}\n\n"
        f"Microduck walking-robot controller entered in the "
        f"[Microduck Arena](https://huggingface.co/spaces/pollen-robotics/microduck-arena) `{event}` event. "
        "61 observations in, 14 joint position targets out, at 50 Hz.\n\n"
        f"Trained with PPO in {trained_in(servo)}.\n"
    )


def policy_path(policy_id: str) -> str:
    return f"policies/{policy_id}/{policy_id}.onnx"


def index_table(policies: list[dict]) -> str:
    rows = ["| ID | Servo | Category | Arena event | Summary |", "|---|---|---|---|---|"]
    for p in sorted(policies, key=lambda p: (p["servos"] != "xl330", p["stem"], p["version"])):
        rows.append(
            f"| [`{p['id']}`](policies/{p['id']}/) | `{p['servos']}` | {p['category']} "
            f"| {p.get('arena_event') or '—'} | {p['description']} |"
        )
    return "\n".join(rows)


def with_index(text: str, policies: list[dict]) -> str:
    """The collection README with the table between its index markers rebuilt."""
    if text.count(INDEX_START) != 1 or text.count(INDEX_END) != 1:
        raise SystemExit(f"The collection README needs one {INDEX_START} and one {INDEX_END}.")
    head, rest = text.split(INDEX_START)
    return f"{head}{INDEX_START}\n{index_table(policies)}\n{INDEX_END}{rest.split(INDEX_END)[1]}"


def collection_entry(index: dict, policy_id: str, sha256: str, *, event: str, description: str,
                     category: str, source: str, mirror: str | None) -> dict | None:
    """The new manifest entry, or None when this ID already holds these very weights."""
    match = POLICY_ID.fullmatch(policy_id)
    if not match:
        raise SystemExit(f"{policy_id!r} is not <stem>-<servo>-<trainer>-vN (servo: xl330 or hd1910).")
    for p in index["policies"]:
        if p["id"] == policy_id:
            if p["sha256"] == sha256:
                return None
            raise SystemExit(f"{policy_id} already holds other weights ({p['sha256'][:12]}…): publish the next vN.")
    same = [p["id"] for p in index["policies"] if p["sha256"] == sha256]
    if same:
        raise SystemExit(f"These weights are already in the collection as {', '.join(same)}.")
    return {
        "id": policy_id,
        "stem": match["stem"],
        "servos": match["servo"],
        "trainer": match["trainer"],
        "version": int(match["version"]),
        "category": category,
        "arena_event": event,
        "file": policy_path(policy_id),
        "sha256": sha256,
        "legacy_repos": [mirror] if mirror else [],
        "source": source,
        "description": description,
    }


def policy_readme(entry: dict) -> str:
    mirrors = "".join(f"- One-policy mirror: [{r}](https://huggingface.co/{r})\n" for r in entry["legacy_repos"])
    return (
        f"# `{entry['id']}`\n\n{entry['description']}\n\n"
        f"- `{entry['id']}.onnx` — SHA-256 `{entry['sha256']}`\n"
        f"- Servo parameters: `{entry['servos']}`; trainer: `{entry['trainer']}`\n"
        f"- Arena event: `{entry['arena_event']}`\n"
        f"- Exported from: `{entry['source']}` in {trained_in(entry['servos'])}\n{mirrors}\n"
        "Interface: 61 observations in, 14 joint position targets out, 50 Hz. "
        "See [`CONTRACT.md`](../../CONTRACT.md).\n"
    )


def policy_id_for(index: dict, line: str, sha256: str) -> str:
    """The ID these weights go under in `line` (<stem>-<servo>-<trainer>): the one already
    holding them, else the next vN."""
    versions = {p["version"]: p for p in index["policies"] if f"{p['stem']}-{p['servos']}-{p['trainer']}" == line}
    for p in versions.values():
        if p["sha256"] == sha256:
            return p["id"]
    return f"{line}-v{max(versions, default=0) + 1}"


def next_policy_id(line: str, onnx: Path, collection: str = COLLECTION) -> str:
    index = json.loads(Path(hf_hub_download(collection, "manifest.json")).read_text())
    return policy_id_for(index, line, hashlib.sha256(onnx.read_bytes()).hexdigest())


def source_path(path: Path) -> str:
    """The ONNX relative to its git checkout: a public card must not carry a local path."""
    path = path.resolve()
    for parent in path.parents:
        if (parent / ".git").exists():
            return str(path.relative_to(parent))
    return path.name


def is_mirror(repo: str, collection: str, token: str) -> bool:
    try:
        card = Path(hf_hub_download(repo, "README.md", token=token)).read_text()
    except (RepositoryNotFoundError, EntryNotFoundError):
        return False
    return f"huggingface.co/{collection}" in card


def check_onnx(path: Path) -> None:
    import onnx

    graph = onnx.load(str(path)).graph
    weights = {i.name for i in graph.initializer}
    inputs = [i for i in graph.input if i.name not in weights]
    widths = [[v.type.tensor_type.shape.dim[-1].dim_value for v in vs] for vs in (inputs, graph.output)]
    if widths != [[61], [14]]:
        raise SystemExit(f"{path}: last dimensions are {widths}, not one 61-wide input and one 14-wide output.")


def publish_collection(args: argparse.Namespace, token: str) -> str | None:
    """Commit the policy to the collection; the commit to pin, or None on a dry run that would write one."""
    api = HfApi(token=token)
    head = api.model_info(args.collection).sha
    read = lambda name: Path(hf_hub_download(args.collection, name, revision=head, token=token)).read_text()  # noqa: E731
    index = json.loads(read("manifest.json"))
    data = args.onnx.read_bytes()
    entry = collection_entry(index, args.policy_id, hashlib.sha256(data).hexdigest(), event=args.event,
                             description=args.description, category=args.category, source=source_path(args.onnx),
                             mirror=args.repo)
    if entry is None:
        print(f"{args.policy_id} already holds these weights: nothing to upload.")
        return head
    index["policies"] = sorted([*index["policies"], entry], key=lambda p: p["id"])
    files = {
        entry["file"]: data,
        f"policies/{args.policy_id}/README.md": policy_readme(entry).encode(),
        "manifest.json": (json.dumps(index, indent=2, ensure_ascii=False) + "\n").encode(),
        "README.md": with_index(read("README.md"), index["policies"]).encode(),
    }
    if args.dry_run:
        print(f"[dry-run] would commit to {args.collection} on top of {head[:8]}:")
        for name, content in files.items():
            print(f"  {name} ({len(content)} bytes)")
        print(json.dumps(entry, indent=2, ensure_ascii=False))
        return None
    # parent_commit: a publication made meanwhile fails this one instead of losing its index row.
    commit = api.create_commit(
        args.collection, [CommitOperationAdd(name, content) for name, content in files.items()],
        commit_message=f"Add {args.policy_id}", parent_commit=head,
    )
    return commit.oid


def publish(args: argparse.Namespace, token: str) -> str:
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="model", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "policy.onnx").write_bytes(args.onnx.read_bytes())
        (folder / "manifest.json").write_text(
            json.dumps(
                manifest(args.name, args.description, args.event, args.kind, args.accessories, args.servo),
                indent=2,
            )
            + "\n"
        )
        (folder / "README.md").write_text(
            readme(args.name, args.description, args.event, args.servo, args.policy_id, args.collection)
        )
        if args.timeline:
            (folder / "timeline.json").write_text(args.timeline.read_text())
        commit = api.upload_folder(repo_id=args.repo, repo_type="model", folder_path=str(folder),
                                   commit_message=f"Publish {args.name} for {args.event}")
    return commit.oid


def entry_ref(args: argparse.Namespace) -> str:
    """What the Arena is asked to race."""
    if args.policy_id and not args.timeline:
        return f"{args.collection}:{policy_path(args.policy_id)}"
    return args.repo


def entry_form(args: argparse.Namespace, revision: str) -> dict:
    form = {"repo_id": entry_ref(args), "revision": revision, "name": args.name}
    if args.livery:
        form["livery"] = args.livery
    if args.command_vx is not None:
        form["command_vx"] = str(args.command_vx)
    return form


def enter(args: argparse.Namespace, token: str, revision: str) -> dict:
    form = entry_form(args, revision)
    response = requests.post(f"{ARENA}/api/events/{args.event}/submit", data=form,
                             headers={"Authorization": f"Bearer {token}"}, timeout=900)
    if response.status_code != 200:
        raise SystemExit(f"Arena refused the entry ({response.status_code}): {response.text}")
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--policy-id", default=None, help="archive in the collection under this ID")
    parser.add_argument("--collection", default=COLLECTION, help=f"collection repo (default: {COLLECTION})")
    parser.add_argument("--servo", default=None, choices=["xl330", "hd1910"],
                        help="taken from --policy-id when given (default: xl330)")
    parser.add_argument("--category", default="arena", choices=["arena", "skill", "walk", "dance"])
    parser.add_argument("--repo", default=None, help="<user>/<name>: a one-policy repo, or the collection entry's mirror")
    parser.add_argument("--event", required=True)
    parser.add_argument("--name", default=None, help="policy name on the board (default: the policy ID, else the repo name)")
    parser.add_argument("--description", default="Microduck policy trained with UniLab.")
    parser.add_argument("--kind", default="perpetual")
    parser.add_argument(
        "--accessories",
        nargs="*",
        default=[],
        help="robot.accessories for the Hub manifest (e.g. rollers)",
    )
    parser.add_argument("--timeline", type=Path, default=None, help="a stage event's timeline.json")
    parser.add_argument("--livery", default=None)
    parser.add_argument("--command-vx", type=float, default=None, help="race at one speed instead of the sweep")
    parser.add_argument("--enter", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; write and submit nothing")
    args = parser.parse_args()
    if not (args.policy_id or args.repo):
        parser.error("give --policy-id, --repo or both")
    if args.timeline and not args.repo:
        parser.error("--timeline needs --repo: the Arena reads timeline.json from a repo's root")
    args.name = args.name or args.policy_id or args.repo.split("/", 1)[1]
    if args.policy_id:
        match = POLICY_ID.fullmatch(args.policy_id)
        if not match:
            parser.error("--policy-id must be <stem>-<servo>-<trainer>-vN (servo: xl330 or hd1910)")
        if args.servo not in (None, match["servo"]):
            parser.error(f"--servo {args.servo} contradicts --policy-id {args.policy_id}")
        args.servo = match["servo"]
    args.servo = args.servo or "xl330"
    check_onnx(args.onnx)
    token = get_token()
    if not token:
        raise SystemExit("No Hugging Face token: run `hf auth login` (a write token) or set HF_TOKEN.")
    if args.repo and not args.policy_id and is_mirror(args.repo, args.collection, token):
        raise SystemExit(f"{args.repo} mirrors {args.collection}: give --policy-id too, so the collection gets it.")
    revisions = {}
    if args.policy_id:
        revisions[args.collection] = publish_collection(args, token)
    if args.repo:
        if args.dry_run:
            print(f"[dry-run] would publish the one-policy repo {args.repo}")
            revisions[args.repo] = None
        else:
            revisions[args.repo] = publish(args, token)
    for repo, revision in revisions.items():
        if revision:
            print(json.dumps({"repo": repo, "revision": revision}))
    if args.enter:
        revision = revisions[entry_ref(args).split(":", 1)[0]]
        if args.dry_run:
            print("[dry-run] would submit:", json.dumps(entry_form(args, revision or "<new commit>")))
        else:
            print(json.dumps(enter(args, token, revision), indent=2)[:4000])


if __name__ == "__main__":
    main()
