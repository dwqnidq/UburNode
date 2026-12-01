"""Batch-scoped preview evidence from BioNode's paired demo revisions."""

from datetime import datetime, timedelta

from app.server.somni.facts.models import DataError
from app.server.somni.facts.preference import aggregate_preference_evidence, number
from app.server.somni.facts.time import parse_date


def _tracks(phases: list[dict]) -> dict:
    return {
        (phase["phase"], str(node.get("node_type") or node.get("node_key") or index)): [
            (track.get("audio_id"), track.get("volume"))
            for track in node["sound"].get("tracks", [])
        ]
        for phase in phases
        for index, node in enumerate(phase.get("nodes", []))
        if node.get("sound") and node["sound"].get("enabled") is not False
    }


def demo_evidence(
    uid: str,
    target_date: str,
    offset: str,
    read_at: datetime,
    batch: str,
    target: dict,
    sources: dict,
) -> dict:
    snapshots, sessions = sources["snapshots"], sources["sessions"]
    expected_dates = {
        (parse_date(target_date) - timedelta(days=day)).isoformat() for day in range(1, 6)
    }
    if (
        len(snapshots) != 10
        or len(sessions) != 5
        or any(r.get("uid") != uid for r in snapshots)
        or any(
            r.get("data_origin") != "daily_demo" or r.get("demo_batch_id") != batch
            for r in [*snapshots, *sessions]
        )
        or {r.get("date") for r in snapshots} != expected_dates
    ):
        raise DataError("FAILED_PRECONDITION", "daily_demo_batch_incomplete")
    pairs = {}
    for snapshot in snapshots:
        group = pairs.setdefault(snapshot.get("date"), {})
        group[snapshot.get("version")] = snapshot
    by_plan = {row.get("plan_id"): row for row in sessions}
    expected_tracks = _tracks(target.get("phases", []))
    mix_by_ref = {}
    candidates = []
    for group in pairs.values():
        first, second = group.get(1), group.get(2)
        if (
            len(group) != 2
            or first is None
            or second is None
            or first.get("demo_role") != "baseline"
            or second.get("demo_role") != "manual_adjustment"
            or first.get("plan_id") != second.get("plan_id")
            or first.get("device_id") != target.get("device_id")
            or second.get("device_id") != target.get("device_id")
            or first.get("plan_id") not in by_plan
            or by_plan[first["plan_id"]].get("plan_version") != 2
        ):
            raise DataError("FAILED_PRECONDITION", "daily_demo_snapshot_pair_invalid")
        before, after = _tracks(first["phases"]), _tracks(second["phases"])
        changed = [key for key in before if before[key] != after.get(key)]
        if changed:
            if len(changed) != 1:
                raise DataError("FAILED_PRECONDITION", "daily_demo_multiple_mixes_changed")
            key = changed[0]
            original, adjusted = before[key], after.get(key, [])
            if (
                expected_tracks.get(key) != original
                or not 1 <= len(original) <= 3
                or len(adjusted) != len(original)
                or any(
                    not audio
                    or audio != next_audio
                    or not number(value, "volume")
                    or not number(previous, "volume")
                    or value > previous
                    or (previous > 0 and value == 0 and len(original) > 1)
                    for (audio, previous), (next_audio, value) in zip(
                        original, adjusted, strict=True
                    )
                )
                or len({audio for audio, _ in original}) != len(original)
            ):
                raise DataError("FAILED_PRECONDITION", "daily_demo_mix_target_mismatch")
            reference = f"snapshots:{second['snapshot_id']}"
            mix_by_ref[reference] = key
            candidates.append(
                {
                    "night": first["date"],
                    "phase": key[0],
                    "node_key": key[1],
                    "before_snapshot_id": first["snapshot_id"],
                    "after_snapshot_id": second["snapshot_id"],
                    "session_id": by_plan[first["plan_id"]]["session_id"],
                    "tracks": [
                        {"audio_id": audio, "before": old, "after": new}
                        for (audio, old), (_, new) in zip(original, adjusted, strict=True)
                    ],
                }
            )
    # The legacy demo rows omit previewing; only this authenticated, isolated batch
    # may use its synthesized schedule as a test execution. Normal rows are unchanged.
    result = aggregate_preference_evidence(
        uid,
        target_date,
        offset,
        snapshots=snapshots,
        sessions=[{**row, "previewing": False} for row in sessions],
        operations=[],
        read_at=read_at,
    )
    exposure_rows = result["exposures"]
    observations = result["observations"]
    qualified = [
        row
        for row in observations
        if row.get("source") == "snapshot"
        and row.get("applied") is True
        and any(ref in mix_by_ref for ref in row.get("source_refs", []))
    ]
    if mix_by_ref:
        if len(mix_by_ref) != 5 or len({r["night"] for r in qualified}) != 5:
            raise DataError("FAILED_PRECONDITION", "daily_demo_mix_evidence_incomplete")
        keys = {(r["phase"], r["node_key"], r["resource_id"]) for r in qualified}
        expected_keys = {
            (row["phase"], row["node_key"], track["audio_id"])
            for row in candidates
            for track in row["tracks"]
            if track["before"] != track["after"]
        }
        if keys != expected_keys or any(
            len(
                {
                    r["night"]
                    for r in qualified
                    if (r["phase"], r["node_key"], r["resource_id"]) == key
                }
            )
            != 5
            for key in keys
        ):
            raise DataError("FAILED_PRECONDITION", "daily_demo_track_evidence_incomplete")
        result["demo_node_volume"] = candidates
        result["observations"] = qualified
        result["exposures"] = [
            r for r in exposure_rows if (r["phase"], r["node_key"], r["resource_id"]) in keys
        ]
    elif not observations:
        raise DataError("FAILED_PRECONDITION", "daily_demo_evidence_incomplete")
    result["synthetic"] = True
    result["demo_context"] = {"batch_id": batch, "preview_only": True, "persistable": False}
    return result
