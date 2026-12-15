"""Direct native contact review of an already sealed whole-image reading.

A fragment group can supply context inside a material. Neither its id, an
indirect route nor a category prior is an order. Every new relation must
name two *original-size*, four-connected, visible banks.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np

from . import (
    edge_roles,
    fragment_groups,
    fragment_links,
    layer_order,
    occlusion_banks,
    occlusion_roles,
    occlusion_shape,
    occlusion_vote,
    role_review,
    scene_contacts,
    scene_links,
)
from . import visible_parts as vp
from .reading_review import _project


def roles(f):
    ids = np.where(f.visible, f.ids, np.uint16(0))
    prop, strength = edge_roles.propose(ids, f.family, f.lab, f.ink, f.other.astype("u1"), f.pen)
    narrow = role_review.review(f, prop, strength)
    panels = list(occlusion_roles.panels(f))
    tufts = list(occlusion_roles.fringe(f))
    return narrow + panels + tufts, {
        "proposed_pixels": int(np.count_nonzero(prop)),
        "reviewed_edges": len(narrow),
        "reviewed_panels": len(panels),
        "fringe_extensions": len(tufts),
    }


def _retained(view, previous, owners, prior, changed):
    """Keep every surviving witness. No inherited verdict on changed banks."""
    result = []
    for row in prior:
        if changed:
            row = scene_links._follow_seam(previous, owners, row, view.width)
        if any(owners[y, x] != k for k, (x, y) in zip(row["parts"], row["banks"], strict=True)):
            continue
        r = deepcopy(row)
        r.pop("vision_state", None)
        r.pop("vision_card", None)
        r["grid"] = view.grid.locate(*r["banks"][0])
        result.append(r)
    return result


def _groups(f, owners, material, labels, native, rows):
    work = _project(owners, f.shape)
    links = fragment_links.measure_links(
        np.where(f.visible, work, np.uint16(0)), _project(material, f.shape), f.lab, f.ink, f.pen
    )
    names = {k: vp.FAMILIES.index(name) for k, name in labels.items()}
    # A one-pixel intervening trim or ink stroke may disappear on the work
    # grid. Require the native boundary before allowing a continuous link.
    for link in links:
        pair = tuple(link["parts"])
        edge = native.get(pair)
        if edge is None or len(edge) < max(5, 2 * f.original.pen):
            link["reason"] = "no_native_support"
        else:
            x, y, u, v = edge.T
            if (f.original.ink[y, x] | f.original.ink[v, u]).mean() > 0.15:
                link["reason"] = "native_ink"
    groups = fragment_groups.group_surfaces(names, links, rows)
    lookup = np.zeros(max(groups, default=0) + 1, dtype="u2")
    for k, v in groups.items():
        lookup[k] = v
    return groups, lookup, links


def _remeasure(owners, prior, pen):
    """A label change need not erase a stroke. Remeasure the two arcs in
    the old neighbourhood using the new ids. Do not inherit an order that
    came from attachment semantics or predicted depth alone.
    """
    found = defaultdict(list)
    for row in prior:
        head = row["front"]
        if head is None or not any(
            e["source"] == "contour" and e["front"] == head and e["weight"] >= 1.4 for e in row["evidence"]
        ):
            continue
        pair = [int(owners[y, x]) for x, y in row["banks"]]
        if pair == row["parts"] or len(set(pair)) < 2 or not all(pair):
            continue
        check = layer_order.contour_vote(owners, dict(row, parts=pair), pen)
        if check and check[0] == pair[row["parts"].index(head)]:
            found[tuple(sorted(pair))].append(
                (
                    np.mean(row["banks"], axis=0),
                    {"front": check[0], "source_contact": row["id"], "support": check[1]},
                )
            )
    return found


def _hosts(native, labels, table, owners):
    """Only count contact with hosts that are physically present."""
    share = defaultdict(Counter)
    for (a, b), edges in native.items():
        for x, y in ((a, b), (b, a)):
            if labels[x] in ("trim", "extra"):
                share[x][y] += len(edges)
    result = {}
    perimeters = fragment_links._part_perimeters(owners)
    for piece, counts in share.items():
        host, length = counts.most_common(1)[0]
        if labels[host] not in ("hair", "cloth", "arm", "leg", "shoe"):
            continue
        if length < 10 or length / max(1, int(perimeters[piece])) < 0.65:
            continue
        if table[piece]["pixels"] < 0.18 * table[host]["pixels"]:
            result[tuple(sorted((piece, host)))] = host
    return result


def _companion(groups, peers, pair, centre, span):
    """Corroboration only. Never manufacture a direct contact from a group."""
    ids = set(fragment_groups.direct_members(groups, pair, peers))
    canonical = {groups[k]: k for k in pair}
    heads = {
        canonical[groups[r["front"]]]
        for r in peers
        if r["id"] in ids
        and r["front"] is not None
        and not r.get("review")
        and set(r["parts"]) != set(pair)
        and np.linalg.norm(np.mean(r["banks"], axis=0) - centre) < span
    }
    return heads.pop() if len(heads) == 1 else None


def _decision(m, vote, shape, previous, peer):
    """Combine two local readings. Depth alone cannot reverse an order."""
    old = previous["front"] if previous else None
    if previous and previous["cue"] == "local_cycle":
        return None
    strong = {
        e["front"]
        for e in (previous or {}).get("evidence", [])
        if e["source"] in ("cast", "bridge", "contour") and e["weight"] >= 1.4
    }
    pick = vote["front"]
    shade = (m.get("cast") or {}).get("front")
    if vote["reason"] == "measurement_conflict" or m.get("optical_conflict") or m.get("obstruction"):
        return None
    retry = m.get("remeasured")
    if (
        retry
        and old is None
        and pick in (None, retry["front"])
        and shade in (None, retry["front"])
        and peer in (None, retry["front"])
        and m["paired"] >= 4
        and (m["ink"] >= 0.25 or m["delta_e"] >= 10)
        and not strong - {retry["front"]}
    ):
        return retry["front"], "rechecked_contour"
    if shape:
        front = shape["front"]
        terminal = any(
            e["front"] == front and e["source"] == "terminal" for e in (previous or {}).get("evidence", [])
        )
        independent = shape["reason"] in ("boot_opening", "skirt_opening", "sleeve_opening") and (
            shape["along"] >= 0.68 and shape["offset"] <= 1.48 and shape["far"] >= 0.42
        )
        optical = m["paired"] >= 4 and (m["ink"] >= 0.23 or m["delta_e"] >= 9)
        # An opposed depth estimate is common on unlit cloth or dark bangs.
        # A clearly traced visual termination can overrule that estimate;
        # an actual bridge, shadow or opposing optical T cannot be ignored.
        if (
            not strong - {front}
            and peer in (None, front)
            and optical
            and shade in (None, front)
            and not (pick not in (None, front) and set(vote["sources"]) & {"cue", "host"})
            and (
                old is None
                or terminal
                or independent
                or shade == front
                or (pick == front and "cue" in vote["sources"])
            )
        ):
            return front, shape["reason"]
    if shade is not None:
        if pick != shade or strong - {shade} or peer not in (None, shade):
            return None
        if "previous" not in vote["sources"] and m["paired"] >= 5:
            return shade, "supported_cast"
    if vote["reason"] == "overturned_previous" and not strong - {pick} and peer in (None, pick):
        return pick, "corroborated_crossing"
    if old is None and pick and vote["reason"] == "local" and peer in (None, pick):
        sources = set(vote["sources"])
        if m["paired"] >= 4 and (m["delta_e"] >= 8 or m["ink"] >= 0.22):
            if len(sources) >= 2 or ("cue" in sources and vote["confidence"] >= 0.88):
                return pick, "measured_termination"
            if sources == {"host"} and m["samples"] >= 10:
                return pick, "visible_mount"
            if peer == pick and sources == {"depth"}:
                return pick, "continuous_panel"
    return None


def _change(row, decision, evidence):
    front, reason = decision
    old = row["front"]
    if front == old:
        return
    back = next(k for k in row["parts"] if k != front)
    weight = 2.35
    row.update(
        front=front,
        back=back,
        review=True,
        state="attachment" if reason == "visible_mount" else "hypothesis",
        cue=reason,
        scores=[weight if k == front else 0.0 for k in row["parts"]],
        margin=weight,
    )
    row["evidence"].append({"source": "native_review", "front": front, "weight": weight, "cue": reason})
    row["occlusion"] = dict(evidence, before=old)


def _commit(rows, pending):
    """Try only new directions. A proposed cycle cannot erase a bystander.

    Multiple witnesses can cover the same ordered pair in a grid cell.
    Reverse a set of them together, only if the remaining graph permits it.
    """
    graphs = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        if row["front"] is not None:
            graphs[row["grid"]][row["front"]][row["back"]] += 1
    changes = defaultdict(list)
    for row, pick, evidence in pending:
        back = next(k for k in row["parts"] if k != pick[0])
        changes[row["grid"], pick[0], back].append((row, pick, evidence))
    decisions = []
    for grid, front, back in sorted(changes):
        group = changes[grid, front, back]
        graph = graphs[grid]
        reversals = sum(r["front"] == back for r, _, _ in group)
        graph[back][front] -= reversals
        queue = [back]
        seen = set()
        while queue:
            node = queue.pop()
            if node not in seen:
                seen.add(node)
                queue.extend(k for k, n in graph[node].items() if n > 0)
        safe = front not in seen and (grid, back, front) not in changes
        if safe:
            graph[front][back] += len(group)
        else:
            graph[back][front] += reversals
        for row, pick, evidence in group:
            before = row["front"]
            if safe:
                _change(row, pick, evidence)
            else:
                row.update(review=True, conflict_reason="proposed_local_cycle")
            decisions.append(
                {
                    "id": row["id"],
                    "before": before,
                    "proposed": front,
                    "after": row["front"],
                    "accepted": safe,
                }
            )
    return decisions


def update(view, f, prior_rows, owners, material, nodes, marks, arcs, reclassified):
    del marks, arcs
    rows = _retained(view, f.original.owners, owners, prior_rows, reclassified)
    table = {r["id"]: r for r in nodes}
    labels = {k: n["material"] for k, n in table.items()}
    native = occlusion_banks.collect(owners, view.raw[..., 3])
    groups, lookup, links = _groups(f, owners, material, labels, native, rows)
    hosts = _hosts(native, labels, table, owners)
    remapped = _remeasure(owners, prior_rows, view.width) if reclassified else {}
    refs = [scene_links._reference(row, f) for row in rows]
    work = _project(owners, f.shape)
    measured = scene_contacts.analyse(work, f.lab, f.depth, f.ink, f.pen, labels, f.profile, refs)
    match = {key: m for m in measured for key in m["evidence"]["references"]}
    by_pair, by_group = defaultdict(list), defaultdict(list)

    def members(pair):
        return tuple(sorted(groups[k] for k in pair))

    for row in rows:
        pair = tuple(sorted(row["parts"]))
        by_pair[pair].append(row)
        by_group[members(pair)].append(row)
    last = max((r["id"] for r in prior_rows), default=0)
    radius = max(12 * view.width, 0.15 * f.face_width / f.scale.mean(), 10)
    outcomes, shapes, traces = Counter(), Counter(), []
    endings = Counter()
    # Make all judgements against the same pre-vote rows. Sibling and group
    # support cannot echo a new verdict later in the same pass.
    pending = []
    for pair, edges in native.items():
        a, b = pair
        if labels[a] == labels[b] or "unknown" in (labels[a], labels[b]):
            continue
        for win in occlusion_banks.windows(pair, edges, by_pair[pair], owners.shape[1], view.width, radius):
            if len(win.edges) < 5:
                continue
            row = win.row
            m, cue = occlusion_banks.inspect(view, owners, win)
            endings[m["termination"]] += 1
            m["optical_conflict"] = (cue or {}).get("reason") in {
                "optical_disagreement",
                "competing_evidence",
                "competing_scales",
            }
            centre = np.mean(m["banks"], axis=0)
            matches = [item for x, item in remapped.get(pair, []) if np.linalg.norm(x - centre) <= radius]
            if matches and len({item["front"] for item in matches}) == 1:
                m["remeasured"] = max(matches, key=lambda e: e["support"])
            old = row["front"] if row else None
            host = hosts.get(pair)
            if host and m["paired"] >= 4 and (m["ink"] >= 0.2 or m["delta_e"] >= 12):
                m["evidence"] = {"host": host, "host_source": "physical"}
            local = [m]
            further = match.get(row["id"]) if row else None
            if (
                further
                and np.linalg.norm((np.mean(further["banks"], axis=0) + 0.5) / f.scale - 0.5 - centre)
                < radius
            ):
                local.append(further)
            vote = occlusion_vote.adjudicate(list(pair), old, local, cue, f.profile["layers"])
            outcomes[vote["reason"]] += 1
            shape = occlusion_shape.infer(f, win, m, owners, lookup, table)
            if shape:
                shapes[shape["reason"]] += 1
            peer = _companion(groups, by_group[members(pair)], pair, centre, 2 * radius)
            pick = _decision(m, vote, shape, row, peer)
            evidence = {
                "banks": m["banks"],
                "parts": list(pair),
                "samples": m["samples"],
                "paired": m["paired"],
                "ink": round(m["ink"], 4),
                "delta_e": round(m["delta_e"], 3),
                "cue": cue,
                "obstruction_at_banks": m["obstruction"],
                "remeasured": m.get("remeasured"),
                "vote": vote,
                "geometry": shape,
                "peer": peer,
                "cast": m["cast"],
                "work_agreement_checked": len(local) > 1,
            }
            if not pick or pick[0] == old:
                if row and (
                    vote["conflict"] or m["optical_conflict"] or (old and shape and shape["front"] != old)
                ):
                    row["review"] = True
                    reason = (
                        "optical_disagreement"
                        if m["optical_conflict"]
                        else "opposing_geometry"
                        if old and shape and shape["front"] != old
                        else vote["reason"]
                    )
                    row["conflict_reason"] = reason
                    traces.append(
                        {"id": row["id"], "reason": reason, "before": old, "observed": vote["front"]}
                    )
                continue
            if row is None:
                # Do not hide a nearby existing verdict by inserting a
                # speculative new row a fraction of a pen width closer.
                if any(
                    r["front"] not in (None, pick[0])
                    and np.linalg.norm(np.mean(r["banks"], axis=0) - centre) < radius
                    for r in by_pair[pair]
                ):
                    continue
                last += 1
                row = scene_links._new_row(view, m, m["banks"], last, labels, np.ones(2))
                rows.append(row)
            pending.append((row, pick, evidence))
    decisions = _commit(rows, pending)
    # A rejected new row must not mask a still valid witness at query time.
    original_ids = {r["id"] for r in prior_rows}
    rows = [r for r in rows if r["front"] is not None or r["id"] in original_ids]
    summary = {
        "native_windows": sum(outcomes.values()),
        "groups": len(set(groups.values())),
        "linked_fragments": sum(k != v for k, v in groups.items()),
        "conflicts": len(traces),
        "new_orders": sum(x["before"] is None and x["after"] is not None for x in decisions),
        "reversals": sum(x["before"] is not None and x["accepted"] for x in decisions),
        "blocked_cycles": sum(not x["accepted"] for x in decisions),
    }
    return rows, {
        "measured": len(measured),
        "outcomes": dict(outcomes),
        "terminations": dict(endings),
        "shapes": dict(shapes),
        "groups": [[k, v] for k, v in groups.items() if k != v],
        "links": links,
        "decisions": decisions,
        "contested": traces,
        "summary": summary,
    }


def check(scene, data):
    """Reject swapped bank coordinates or fabricated groups on reopening."""
    info = data["contacts"]
    if info["summary"] != data["meta"].get("occlusion") or data["feedback"] is not None:
        raise ValueError("Missing native contact summary")
    labels = {k: vp.FAMILIES.index(n["material"]) for k, n in scene.nodes.items()}
    for k, v in info["groups"]:
        if (
            k not in labels
            or v not in labels
            or v >= k
            or labels[k] != labels[v]
            or labels[k] not in fragment_groups.MERGEABLE
        ):
            raise ValueError("Inconsistent visible fragment grouping")
    for row in scene.rows:
        record = row.get("occlusion")
        if record is None:
            continue
        a, b = record["parts"]
        (x, y), (u, v) = record["banks"]
        if (
            set(row["parts"]) != {a, b}
            or abs(x - u) + abs(y - v) != 1
            or not (
                0 <= x < scene.view.size[0]
                and 0 <= y < scene.view.size[1]
                and 0 <= u < scene.view.size[0]
                and 0 <= v < scene.view.size[1]
            )
            or scene.owners[y, x] != a
            or scene.owners[v, u] != b
            or min(scene.view.raw[y, x, 3], scene.view.raw[v, u, 3]) < 230
        ):
            raise ValueError("Missing direct native banks")
    # These checks supplement file checksums. Rewriting a manifest must
    # not turn a disputed row or advisory group into a different decision.
    mapped = dict(info["groups"])
    if len(mapped) != len(info["groups"]) or set(mapped) & set(mapped.values()):
        raise ValueError("Invalid representative ids")
    kept = {r["id"]: r for r in scene.rows if r.get("occlusion") is not None}
    decisions = info["decisions"]
    if len({item["id"] for item in decisions}) != len(decisions):
        raise ValueError("Duplicate native decision")
    for item in decisions:
        if not item["accepted"]:
            if item["id"] in kept or item["after"] != item["before"]:
                raise ValueError("A cycle altered the old order")
            continue
        row = kept.pop(item["id"], None)
        if (
            row is None
            or item["after"] != row["front"]
            or item["proposed"] != row["front"]
            or item["before"] != row["occlusion"]["before"]
            or item["before"] == item["after"]
            or row["front"] is None
            or not row["review"]
        ):
            raise ValueError("Inconsistent direction in a native decision")
    summary = info["summary"]
    if kept or summary != {
        "native_windows": sum(info["outcomes"].values()),
        "groups": len(labels) - len(mapped),
        "linked_fragments": len(mapped),
        "conflicts": len(info["contested"]),
        "new_orders": sum(d["before"] is None and d["accepted"] for d in decisions),
        "reversals": sum(d["before"] is not None and d["accepted"] for d in decisions),
        "blocked_cycles": sum(not d["accepted"] for d in decisions),
    }:
        raise ValueError("Incomplete native decision summary")


def validate_parent(before, after):
    """Reproduce group vetoes from the parent rows; no silent order changes."""
    data = after.world.data["contacts"]
    original = {r["id"]: r for r in before.rows}
    valid = {r["id"] for r in after.rows if r["id"] in original}
    labels = {k: vp.FAMILIES.index(n["material"]) for k, n in after.nodes.items()}
    groups = fragment_groups.group_surfaces(labels, data["links"], [original[k] for k in valid])
    if data["groups"] != [[k, v] for k, v in groups.items() if k != v]:
        raise ValueError("Fragment links disagree with their native parent")
    for row in after.rows:
        witness = row.get("occlusion")
        old = original.get(row["id"])
        if old is None:
            if not witness or witness["before"] is not None:
                raise ValueError("New order lacks a direct witness")
        elif old["parts"] != row["parts"] or old["front"] != (witness["before"] if witness else row["front"]):
            raise ValueError("Parent order changed without explanation")
