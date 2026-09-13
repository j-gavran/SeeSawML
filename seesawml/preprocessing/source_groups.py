import argparse
from typing import TYPE_CHECKING, Any

from seesawml.utils.logging import logger

if TYPE_CHECKING:
    from f9columnar.ml.sources import SourceConfig


def group_sources_by_id(sources: list["SourceConfig"], merge: bool) -> list[list["SourceConfig"]]:
    """Return source groups for the per-group preprocessing loops.

    `merge=True`  -> sources are bucketed by `source_id`, preserving yaml order
                     within each bucket. The first member is the "primary".
    `merge=False` -> identity: one group per source (matches the no-flag behavior
                     bit-for-bit so callers can use the same loop unconditionally).
    """
    if not merge:
        return [[s] for s in sources]

    groups: dict[int, list["SourceConfig"]] = {}
    for s in sources:
        groups.setdefault(int(s.source_id), []).append(s)

    return [groups[sid] for sid in sorted(groups)]


def log_group_summary(groups: list[list["SourceConfig"]], action: str) -> None:
    """Log the grouping decision so the user can confirm the merge structure."""
    has_merge = any(len(g) > 1 for g in groups)
    if not has_merge:
        return None

    lines = [f"{action}: --merge-source-ids active, {len(groups)} group(s):"]
    for g in groups:
        names = [s.name for s in g]
        lines.append(f"  source_id={g[0].source_id}: {names} (primary={g[0].name!r})")

    logger.info("\n".join(lines))

    return None


def resolve_merge_source_ids(args: argparse.Namespace, dataset_yaml: dict[str, Any]) -> bool:
    """Resolve the merge-source-ids decision from the CLI flag and the dataset config."""
    if bool(getattr(args, "merge_source_ids", False)):
        return True

    return bool(dataset_yaml.get("merge_source_ids", False))


def add_merge_source_ids_arg(parser: argparse.ArgumentParser) -> None:
    """Wire the `--merge-source-ids` flag onto a CLI subparser."""
    parser.add_argument(
        "--merge-source-ids",
        dest="merge_source_ids",
        action="store_true",
        help=(
            "Pool sources that share a `source_id` and write the same content "
            "under each member source name. Use when multiple source names "
            "represent the same physics (different run periods etc.)."
        ),
    )
