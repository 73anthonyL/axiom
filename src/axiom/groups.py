"""Checks of lm-evaluation-harness groups: a group averages the marks of its members, and leaves out
members without that mark after a warning in the log. Reads only the YAML files."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from axiom.graders import Complaint

DEFAULT = {"multiple_choice": ["acc", "acc_norm"], "loglikelihood": ["perplexity", "acc"],
           "loglikelihood_rolling": ["word_perplexity", "byte_perplexity", "bits_per_byte"],
           "generate_until": ["exact_match"]}


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor("!function", lambda loader, node: Function(node.value))


class Function(str):
    """The name of a function that a YAML file refers to. As a mark, it can give marks with other
    names, which the file does not show."""


def read(file: Path) -> dict:
    """A YAML file with the files that it includes. Its own settings win."""
    settings = yaml.load(file.read_text(), Loader) or {}
    include = settings.pop("include", None) or []
    merged: dict = {}
    for other in reversed([include] if isinstance(include, str) else include):
        merged |= read(file.parent / other)
    return merged | settings


@dataclass
class Node:
    """A task (columns) or a group (members)."""
    name: str
    columns: set[tuple[str, str]] | None = None  # mark and filter; None if not known
    members: list[Node] = field(default_factory=list)
    averages: list[dict] = field(default_factory=list)
    listed: list[str] = field(default_factory=list)

    def tasks(self) -> dict[str, Node]:
        if not self.members:
            return {self.name: self}
        return {k: v for m in self.members for k, v in m.tasks().items()}

    def groups(self) -> list[Node]:
        return [self, *(g for m in self.members if m.members for g in m.groups())]


def columns(settings: dict) -> set[tuple[str, str]] | None:
    if "class" in settings or "task" not in settings and "output_type" not in settings:
        return None
    metrics = settings.get("metric_list")
    names = [m["metric"] for m in metrics] if metrics else DEFAULT.get(
        settings.get("output_type", "generate_until"), [])
    names = [Function(n.split(".")[-1]) if isinstance(n, Function) else str(n) for n in names]
    filters = [f.get("name", "none") for f in settings.get("filter_list") or []] or ["none"]
    return {(n, f) for n in names for f in filters}


class Groups:
    """Reads groups from the harness's own index: name -> (kind, YAML file, members of a tag)."""

    def __init__(self, index: dict[str, tuple[str, Path | None, list[str]]]):
        self.index = index

    def names(self) -> list[str]:
        return sorted(n for n, (kind, file, _) in self.index.items() if kind == "group" and file)

    def of(self, member, extra: dict | None = None) -> list[Node]:
        """The nodes for one entry of a list of members."""
        if isinstance(member, dict):
            if "group" in member:
                return [self.group(member["group"], member)]
            name = member.get("task")
            if isinstance(name, list):
                return [self.group("", member)]
            known = self.index.get(name)
            base = read(known[1]) if known and known[1] else {}
            return [Node(name, columns(base | member))]
        kind, file, tagged = self.index.get(member, ("", None, []))
        if kind == "tag":
            return [n for t in tagged for n in self.of(t)]
        if kind == "group" and file:
            return [self.group(member, read(file))]
        return [Node(member, columns(read(file)) if file else None)]

    def group(self, name: str, settings: dict) -> Node:
        members = settings.get("task") or []
        members = members if isinstance(members, list) else [members]
        averages = settings.get("aggregate_metric_list") or []
        return Node(name, members=[n for m in members for n in self.of(m)],
                    averages=averages if isinstance(averages, list) else [averages],
                    listed=[m for m in members if isinstance(m, str)])

    def check(self, name: str) -> list[Complaint]:
        out = []
        for group in self.of(name)[0].groups():
            tasks = group.tasks()
            for listed, times in Counter(group.listed).items():
                if times > 1:
                    out.append(Complaint("member twice", "the group lists a member twice", times,
                                         len(group.listed), group.name, listed))
                if listed not in self.index:
                    out.append(Complaint("unknown member", "the group lists a task that does not "
                                         "exist", 1, len(group.listed), group.name, listed))
            if not group.averages or any(t.columns is None for t in tasks.values()):
                continue
            clear = not any(isinstance(m, Function) for t in tasks.values() for m, _ in t.columns)
            counted: set[str] = set()
            for average in group.averages:
                metric = str(average.get("metric")).split(".")[-1]
                wanted = average.get("filter_list")
                for f in [wanted] if isinstance(wanted, str) else wanted or [None]:
                    have = {n for n, t in tasks.items()
                            if any(m == metric and f in (None, g) for m, g in t.columns)}
                    counted |= have
                    if not have:
                        found = sorted({m for t in tasks.values() for m, _ in t.columns})
                        out.append(Complaint(
                            "no group score", "the group averages a mark that no member has",
                            len(tasks), len(tasks), group.name,
                            sure=clear and len(group.averages) == 1,
                            example=f"{metric}{f' ({f})' if f else ''}; members have "
                                    + ", ".join(found)))
            without = sorted(set(tasks) - counted)
            if counted and without:
                out.append(Complaint(
                    "left out", "members without the averaged mark do not count in the group's "
                    "score", len(without), len(tasks), group.name, ", ".join(without[:5]),
                    sure=clear))
        return out
