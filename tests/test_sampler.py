"""End-to-end tests for the sampler API, exercising every stated requirement."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "sampler.db"))
    with TestClient(app) as c:
        yield c


def make_round(client, samples, batch_size, ranks, round_id="r1"):
    resp = client.post(
        "/rounds",
        json={
            "round_id": round_id,
            "samples": samples,
            "batch_size": batch_size,
            "ranks": ranks,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def fetch(client, round_id, step, rank):
    resp = client.post(f"/rounds/{round_id}/steps/{step}/fetch", json={"rank": rank})
    assert resp.status_code == 200, resp.text
    return resp.json()


def confirm(client, round_id, step, rank, generation):
    resp = client.post(
        f"/rounds/{round_id}/steps/{step}/confirm",
        json={"rank": rank, "generation": generation},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def confirm_all(client, round_id, step, ranks, generation):
    for r in ranks:
        confirm(client, round_id, step, r, generation)


# --------------------------------------------------------------------------- #
# round creation
# --------------------------------------------------------------------------- #

def test_create_round_rejects_duplicate_samples(client):
    resp = client.post(
        "/rounds",
        json={"samples": [1, 2, 2], "batch_size": 1, "ranks": ["a"]},
    )
    assert resp.status_code == 400


def test_create_round_rejects_duplicate_ranks(client):
    resp = client.post(
        "/rounds",
        json={"samples": [1, 2], "batch_size": 1, "ranks": ["a", "a"]},
    )
    assert resp.status_code == 400


def test_create_round_rejects_empty_ranks_and_bad_batch_size(client):
    assert client.post(
        "/rounds", json={"samples": [1], "batch_size": 1, "ranks": []}
    ).status_code == 422
    assert client.post(
        "/rounds", json={"samples": [1], "batch_size": 0, "ranks": ["a"]}
    ).status_code == 422


def test_create_round_rejects_duplicate_round_id(client):
    make_round(client, [1, 2, 3], 1, ["a"])
    resp = client.post(
        "/rounds",
        json={"round_id": "r1", "samples": [4], "batch_size": 1, "ranks": ["a"]},
    )
    assert resp.status_code == 409


def test_sample_id_types_preserved(client):
    make_round(client, ["s0", "s1", 7, "s3"], 2, ["a"], round_id="types")
    assert fetch(client, "types", 0, "a")["samples"] == ["s0", "s1"]
    assert fetch(client, "types", 1, "a")["samples"] == [7, "s3"]


# --------------------------------------------------------------------------- #
# step-by-step, ordered, non-overlapping distribution
# --------------------------------------------------------------------------- #

def test_distribution_in_rank_order_without_overlap(client):
    state = make_round(client, list(range(10)), 3, ["r0", "r1"])
    assert state["total_steps"] == 2  # step_size = 6, ceil(10/6) = 2

    assert fetch(client, "r1", 0, "r0")["samples"] == [0, 1, 2]
    assert fetch(client, "r1", 0, "r1")["samples"] == [3, 4, 5]
    # last step: one full batch, one short batch
    assert fetch(client, "r1", 1, "r0")["samples"] == [6, 7, 8]
    assert fetch(client, "r1", 1, "r1")["samples"] == [9]


def test_last_step_allows_empty_batch(client):
    make_round(client, list(range(7)), 3, ["r0", "r1"])
    assert fetch(client, "r1", 1, "r0")["samples"] == [6]
    empty = fetch(client, "r1", 1, "r1")
    assert empty["samples"] == []
    assert empty["is_last_step"] is True


def test_fetch_out_of_range_and_unknown_rank(client):
    make_round(client, list(range(4)), 2, ["r0"])
    assert client.post(
        "/rounds/r1/steps/2/fetch", json={"rank": "r0"}
    ).status_code == 404
    assert client.post(
        "/rounds/r1/steps/0/fetch", json={"rank": "ghost"}
    ).status_code == 403
    assert client.post(
        "/rounds/nope/steps/0/fetch", json={"rank": "r0"}
    ).status_code == 404


# --------------------------------------------------------------------------- #
# idempotent fetch and prefetch
# --------------------------------------------------------------------------- #

def test_refetch_returns_identical_batch(client):
    make_round(client, list(range(10)), 3, ["r0", "r1"])
    first = fetch(client, "r1", 0, "r1")
    second = fetch(client, "r1", 0, "r1")
    assert first == second


def test_prefetch_next_step_before_current_completes(client):
    make_round(client, list(range(12)), 3, ["r0", "r1"])
    nxt = fetch(client, "r1", 1, "r0")
    assert nxt["samples"] == [6, 7, 8]
    assert client.get("/rounds/r1").json()["completed_steps"] == 0


# --------------------------------------------------------------------------- #
# out-of-order confirmations, contiguous progress
# --------------------------------------------------------------------------- #

def test_out_of_order_confirmations_advance_only_contiguously(client):
    make_round(client, list(range(18)), 3, ["r0", "r1"])  # 3 steps
    # confirm step 1 fully before step 0 is touched
    confirm_all(client, "r1", 1, ["r0", "r1"], 0)
    assert client.get("/rounds/r1").json()["completed_steps"] == 0
    # step 0 partially confirmed: still no progress
    confirm(client, "r1", 0, "r0", 0)
    assert client.get("/rounds/r1").json()["completed_steps"] == 0
    # completing step 0 releases both contiguous steps at once
    res = confirm(client, "r1", 0, "r1", 0)
    assert res["completed_steps"] == 2
    state = client.get("/rounds/r1").json()
    assert state["completed_steps"] == 2
    assert state["last_completed_step"] == 1
    # finish the round
    confirm_all(client, "r1", 2, ["r0", "r1"], 0)
    state = client.get("/rounds/r1").json()
    assert state["completed"] is True
    assert state["consumed_samples"] == 18


def test_duplicate_confirm_is_idempotent(client):
    make_round(client, list(range(6)), 3, ["r0", "r1"])
    first = confirm(client, "r1", 0, "r0", 0)
    second = confirm(client, "r1", 0, "r0", 0)
    assert first["counted"] and second["counted"]
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert client.get("/rounds/r1").json()["completed_steps"] == 0


# --------------------------------------------------------------------------- #
# regrouping
# --------------------------------------------------------------------------- #

def test_regroup_redistributes_from_completed_position(client):
    make_round(client, list(range(100)), 5, ["a", "b"])  # step_size 10
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    confirm_all(client, "r1", 1, ["a", "b"], 0)  # 20 samples consumed
    # an unfinished step and a prefetch in the old group
    fetch(client, "r1", 2, "a")
    fetch(client, "r1", 3, "b")

    resp = client.put("/rounds/r1/group", json={"ranks": ["x", "y", "z"]})
    assert resp.status_code == 201, resp.text
    state = resp.json()
    assert state["generation"] == 1
    assert state["base_offset"] == 20
    assert state["step_size"] == 15
    assert state["total_steps"] == 6  # ceil(80 / 15)
    assert state["completed_steps"] == 0

    # new group slices from sample 20 onward, in new rank order
    assert fetch(client, "r1", 0, "x")["samples"] == [20, 21, 22, 23, 24]
    assert fetch(client, "r1", 0, "z")["samples"] == [30, 31, 32, 33, 34]
    # old group members are no longer served
    assert client.post(
        "/rounds/r1/steps/0/fetch", json={"rank": "a"}
    ).status_code == 403


def test_regroup_allows_new_batch_size(client):
    make_round(client, list(range(100)), 5, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)  # 10 consumed
    state = client.put(
        "/rounds/r1/group", json={"ranks": ["x"], "batch_size": 9}
    ).json()
    assert state["batch_size"] == 9
    assert state["step_size"] == 9
    assert fetch(client, "r1", 0, "x")["samples"] == list(range(10, 19))


def test_late_confirmation_from_old_group_is_void(client):
    make_round(client, list(range(100)), 5, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    client.put("/rounds/r1/group", json={"ranks": ["x", "y"]})

    late = client.post(
        "/rounds/r1/steps/1/confirm", json={"rank": "a", "generation": 0}
    )
    assert late.status_code == 200
    body = late.json()
    assert body["counted"] is False
    assert body["reason"] == "stale_generation"
    assert body["current_generation"] == 1
    # progress of the new generation is untouched
    assert client.get("/rounds/r1").json()["completed_steps"] == 0


def test_regroup_then_confirm_uses_new_generation(client):
    make_round(client, list(range(40)), 5, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    client.put("/rounds/r1/group", json={"ranks": ["x", "y"]})
    confirm_all(client, "r1", 0, ["x", "y"], 1)
    state = client.get("/rounds/r1").json()
    assert state["completed_steps"] == 1
    assert state["consumed_samples"] == 20  # 10 before regroup + 10 after


def test_regroup_after_completion_rejected(client):
    make_round(client, list(range(6)), 3, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    resp = client.put("/rounds/r1/group", json={"ranks": ["x"]})
    assert resp.status_code == 409


def test_regroup_cost_is_constant_in_remaining_samples(client):
    """Regrouping must not scan the remaining samples."""
    n = 200_000
    make_round(client, list(range(n)), 10, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    start = time.perf_counter()
    resp = client.put("/rounds/r1/group", json={"ranks": ["x", "y", "z"]})
    elapsed = time.perf_counter() - start
    assert resp.status_code == 201
    state = resp.json()
    assert state["base_offset"] == 20
    assert state["remaining_samples"] == n - 20
    # O(1) regroup is milliseconds; allow an extremely generous bound.
    assert elapsed < 2.0
    # and the new group can immediately fetch from the resumed position
    assert fetch(client, "r1", 0, "x")["samples"] == list(range(20, 30))


# --------------------------------------------------------------------------- #
# restart persistence
# --------------------------------------------------------------------------- #

def test_restart_preserves_confirmations_progress_and_batches(
    tmp_path, monkeypatch
):
    db_file = str(tmp_path / "sampler.db")
    monkeypatch.setenv("DB_PATH", db_file)

    with TestClient(app) as c1:
        make_round(c1, list(range(18)), 3, ["r0", "r1"])
        confirm_all(c1, "r1", 0, ["r0", "r1"], 0)
        confirm(c1, "r1", 1, "r0", 0)  # partial, out of order
        before = fetch(c1, "r1", 1, "r1")

    # simulate a service restart: brand new client over the same database file
    with TestClient(app) as c2:
        state = c2.get("/rounds/r1").json()
        assert state["completed_steps"] == 1
        assert state["last_completed_step"] == 0
        # the partially confirmed step is still pending, not lost, not double-counted
        res = confirm(c2, "r1", 1, "r1", 0)
        assert res["completed_steps"] == 2
        # original batches are still fetchable and identical
        assert fetch(c2, "r1", 1, "r1")["samples"] == before["samples"]
        assert fetch(c2, "r1", 0, "r0")["samples"] == [0, 1, 2]


def test_restart_after_regroup_keeps_new_generation(tmp_path, monkeypatch):
    db_file = str(tmp_path / "sampler.db")
    monkeypatch.setenv("DB_PATH", db_file)

    with TestClient(app) as c1:
        make_round(c1, list(range(50)), 5, ["a", "b"])
        confirm_all(c1, "r1", 0, ["a", "b"], 0)
        c1.put("/rounds/r1/group", json={"ranks": ["x", "y"]})
        confirm(c1, "r1", 0, "x", 1)

    with TestClient(app) as c2:
        state = c2.get("/rounds/r1").json()
        assert state["generation"] == 1
        assert state["ranks"] == ["x", "y"]
        assert state["base_offset"] == 10
        assert state["completed_steps"] == 0  # step 0 only half confirmed
        confirm(c2, "r1", 0, "y", 1)
        assert c2.get("/rounds/r1").json()["completed_steps"] == 1
        assert fetch(c2, "r1", 0, "y")["samples"] == [15, 16, 17, 18, 19]


# --------------------------------------------------------------------------- #
# generation-aware fetching after a card swap
# --------------------------------------------------------------------------- #

def fetch_raw(client, round_id, step, payload):
    return client.post(f"/rounds/{round_id}/steps/{step}/fetch", json=payload)


def test_fetch_with_correct_generation_succeeds_and_wrong_one_rejected(client):
    make_round(client, list(range(12)), 3, ["r0", "r1"])
    client.put("/rounds/r1/group", json={"ranks": ["n0", "n1"]})  # generation 1

    # the new loader names its generation and is served (resumes at offset 0:
    # nothing was confirmed before the swap)
    ok = fetch_raw(client, "r1", 0, {"rank": "n0", "generation": 1})
    assert ok.status_code == 200, ok.text
    assert ok.json()["samples"] == [0, 1, 2]
    assert ok.json()["generation"] == 1

    # a stale loader (old generation) is refused and gets no samples
    stale = fetch_raw(client, "r1", 0, {"rank": "n0", "generation": 0})
    assert stale.status_code == 409
    detail = stale.json()["detail"]
    assert detail["reason"] == "stale_generation"
    assert detail["generation"] == 0
    assert detail["current_generation"] == 1
    assert "samples" not in stale.json()

    # a generation from the future is refused as well
    future = fetch_raw(client, "r1", 0, {"rank": "n0", "generation": 7})
    assert future.status_code == 409
    assert future.json()["detail"]["reason"] == "stale_generation"


def test_rank_only_fetch_ok_until_rank_has_served_in_an_old_group(client):
    make_round(client, list(range(12)), 3, ["a", "b"])  # generation 0
    # rank-only fetch is fine while the rank has never been in an old group
    assert fetch(client, "r1", 0, "a")["samples"] == [0, 1, 2]

    client.put("/rounds/r1/group", json={"ranks": ["a", "c"]})  # generation 1
    # 'a' carries over from the old group: a bare rank request is now refused
    bare = fetch_raw(client, "r1", 0, {"rank": "a"})
    assert bare.status_code == 400
    detail = bare.json()["detail"]
    assert detail["reason"] == "generation_required"
    assert detail["current_generation"] == 1
    assert "samples" not in bare.json()

    # naming the current generation restores service, sliced by the new roster
    ok = fetch_raw(client, "r1", 0, {"rank": "a", "generation": 1})
    assert ok.status_code == 200, ok.text
    assert ok.json()["samples"] == [0, 1, 2]

    # a brand-new rank that only exists in the current group stays rank-only
    assert fetch(client, "r1", 0, "c")["samples"] == [3, 4, 5]


def test_carried_over_rank_must_name_generation_through_later_groups(client):
    make_round(client, list(range(60)), 3, ["a", "b"])
    client.put("/rounds/r1/group", json={"ranks": ["a", "x"]})  # gen 1, 'a' now historic
    client.put("/rounds/r1/group", json={"ranks": ["y", "a"]})  # gen 2
    # still forced to name the generation, even two swaps later
    bare = fetch_raw(client, "r1", 0, {"rank": "a"})
    assert bare.status_code == 400
    assert bare.json()["detail"]["reason"] == "generation_required"
    stale = fetch_raw(client, "r1", 0, {"rank": "a", "generation": 1})
    assert stale.status_code == 409
    ok = fetch_raw(client, "r1", 0, {"rank": "a", "generation": 2})
    assert ok.status_code == 200, ok.text


def test_stale_prefetcher_reusing_a_rank_cannot_touch_new_group(client):
    """The reported bug: an old loader with queued prefetches reuses a rank
    that the new group also uses. Without the guard it would slice new-group
    samples and its echoed generation could then confirm into the new group."""
    make_round(client, list(range(20)), 2, ["gpu0", "gpu1"])
    # old loader prefetches step 1 while still on generation 0
    prefetched = fetch(client, "r1", 1, "gpu0")
    assert prefetched["generation"] == 0

    # card swap: gpu0 keeps its name inside a new group
    client.put("/rounds/r1/group", json={"ranks": ["gpu0", "gpu2", "gpu3"]})

    # the old loader's queued, generation-less request is refused, no samples
    stale_bare = fetch_raw(client, "r1", 0, {"rank": "gpu0"})
    assert stale_bare.status_code == 400
    assert stale_bare.json()["detail"]["reason"] == "generation_required"
    # and even if it stamps its old generation, it is refused rather than
    # handed a slice of the new group
    stale_gen = fetch_raw(client, "r1", 0, {"rank": "gpu0", "generation": 0})
    assert stale_gen.status_code == 409
    assert "samples" not in stale_gen.json()

    # its late confirmation for generation 0 stays void in the new group
    late = client.post(
        "/rounds/r1/steps/1/confirm",
        json={"rank": "gpu0", "generation": 0},
    )
    assert late.json()["counted"] is False
    assert late.json()["reason"] == "stale_generation"
    assert client.get("/rounds/r1").json()["completed_steps"] == 0

    # the current loader, dispatched the new code, is served correctly; the
    # round resumes at base_offset 0 because nothing was confirmed pre-swap
    fresh = fetch_raw(client, "r1", 0, {"rank": "gpu0", "generation": 1})
    assert fresh.status_code == 200
    assert fresh.json()["samples"] == [0, 1]


def test_non_member_rank_is_forbidden_even_with_matching_generation(client):
    make_round(client, list(range(12)), 3, ["a", "b"])
    client.put("/rounds/r1/group", json={"ranks": ["x", "y"]})
    # a rank from an old group naming the current generation still can't fetch
    resp = fetch_raw(client, "r1", 0, {"rank": "a", "generation": 1})
    assert resp.status_code == 403
    assert "samples" not in resp.json()


def test_upgraded_volume_backfills_old_rosters_into_rank_history(
    tmp_path, monkeypatch
):
    """A database written by the pre-upgrade service (no rank_history table)
    keeps working on the same volume, and its historical rosters count when
    deciding whether a rank-only fetch must carry a generation."""
    db_file = str(tmp_path / "sampler.db")

    # build an old-schema database directly, the way the previous version did
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE rounds (
            round_id TEXT PRIMARY KEY, batch_size INTEGER NOT NULL,
            total_samples INTEGER NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE samples (
            round_id TEXT NOT NULL, idx INTEGER NOT NULL, sample_json TEXT NOT NULL,
            PRIMARY KEY (round_id, idx));
        CREATE UNIQUE INDEX samples_unique ON samples (round_id, sample_json);
        CREATE TABLE generations (
            round_id TEXT NOT NULL, seq INTEGER NOT NULL, base_offset INTEGER NOT NULL,
            batch_size INTEGER NOT NULL, ranks_json TEXT NOT NULL,
            step_size INTEGER NOT NULL, completed_steps INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, PRIMARY KEY (round_id, seq));
        CREATE TABLE confirmations (
            round_id TEXT NOT NULL, gen_seq INTEGER NOT NULL, step INTEGER NOT NULL,
            rank_json TEXT NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY (round_id, gen_seq, step, rank_json));
        """
    )
    conn.execute(
        "INSERT INTO rounds VALUES ('r1', 2, 20, '2026-01-01T00:00:00+00:00')"
    )
    conn.executemany(
        "INSERT INTO samples VALUES ('r1', ?, ?)",
        [(i, json.dumps(i)) for i in range(20)],
    )
    conn.execute(
        "INSERT INTO generations VALUES ('r1', 0, 0, 2, ?, 4, 1, 't0')",
        (json.dumps(["a", "b"]),),
    )
    conn.execute(
        "INSERT INTO generations VALUES ('r1', 1, 4, 2, ?, 4, 0, 't1')",
        (json.dumps(["a", "c"]),),
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("DB_PATH", db_file)
    with TestClient(app) as c:
        state = c.get("/rounds/r1").json()
        assert state["generation"] == 1  # old data still readable
        # 'a' appeared in the pre-upgrade generation 0: rank-only fetch refused
        bare = fetch_raw(c, "r1", 0, {"rank": "a"})
        assert bare.status_code == 400
        assert bare.json()["detail"]["reason"] == "generation_required"
        # with the current generation it fetches from the resumed offset
        ok = fetch_raw(c, "r1", 0, {"rank": "a", "generation": 1})
        assert ok.status_code == 200
        assert ok.json()["samples"] == [4, 5]
        # 'c' only exists in the current group: rank-only still works
        assert fetch(c, "r1", 0, "c")["samples"] == [6, 7]

    # a second startup must not re-run or break on the backfill
    with TestClient(app) as c2:
        assert c2.get("/healthz").json() == {"ok": True}


def test_concurrent_regroup_responses_describe_their_own_submission(
    tmp_path, monkeypatch
):
    """Even when the later regroup's response is observed first, every
    response must describe the group state committed by that exact request,
    not whatever generation happens to be newest when the body is built."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "sampler.db"))
    # independent clients: each owns its own portal thread and SQLite
    # connection, matching how real processes hit the service concurrently
    with TestClient(app) as setup, TestClient(app) as c1, TestClient(app) as c2:
        resp = setup.post(
            "/rounds",
            json={
                "round_id": "r1",
                "samples": list(range(120)),
                "batch_size": 2,
                "ranks": ["a", "b"],
            },
        )
        assert resp.status_code == 201, resp.text

        results: dict[str, dict] = {}
        errors: list[Exception] = []
        barrier = threading.Barrier(2)

        def submit(client: TestClient, name: str, ranks: list[str]) -> None:
            try:
                barrier.wait()
                r = client.put("/rounds/r1/group", json={"ranks": ranks})
                assert r.status_code == 201, r.text
                results[name] = r.json()
            except Exception as exc:  # pragma: no cover - failure reporting only
                errors.append(exc)

        t1 = threading.Thread(target=submit, args=(c1, "g1", ["x", "y"]))
        t2 = threading.Thread(target=submit, args=(c2, "g2", ["p", "q", "r"]))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors

        # whichever thread commits first takes seq 1; the invariant is that
        # each response describes its own submission's row, never a mix with
        # the other request's roster or batch geometry
        g1, g2 = results["g1"], results["g2"]
        assert g1["ranks"] == ["x", "y"] and g1["step_size"] == 4
        assert g2["ranks"] == ["p", "q", "r"] and g2["step_size"] == 6
        assert {g1["generation"], g2["generation"]} == {1, 2}
        own = {g1["generation"]: g1, g2["generation"]: g2}
        # the carried-over consumed position is identical and not rescanned
        assert g1["base_offset"] == g2["base_offset"] == 0
        # every response row matches what actually landed in the database
        assert own[1]["ranks"] != own[2]["ranks"]
        assert setup.get("/rounds/r1").json()["generation"] == 2

        # each response must equal the exact generation row committed in SQLite
        db_conn = sqlite3.connect(os.environ["DB_PATH"])
        db_conn.row_factory = sqlite3.Row
        for body in (g1, g2):
            row = db_conn.execute(
                "SELECT ranks_json, step_size, base_offset FROM generations"
                " WHERE round_id = 'r1' AND seq = ?",
                (body["generation"],),
            ).fetchone()
            assert row["ranks_json"] == json.dumps(body["ranks"])
            assert row["step_size"] == body["step_size"]
            assert row["base_offset"] == body["base_offset"]
        db_conn.close()
