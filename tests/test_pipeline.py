"""End-to-end tests for data contracts, feature store, candidate gen, ranker, and FastAPI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app import app
from recsys.candidates import AnnIndex, CandidateGenerator, CooccurrenceIndex, PopularityIndex
from recsys.data_gen import generate_catalog, generate_events
from recsys.evaluate import eval_lists, simulate_bandit_ab
from recsys.feature_store import build_feature_store
from recsys.ingest import validate_contracts
from recsys.pipeline import run_all
from recsys.postprocess import mmr_rerank


def test_data_contracts_and_feature_store(tmp_path):
    items = generate_catalog(n_variants_per_template=2, seed=7)
    events = generate_events(items, n_users=40, n_days=15, seed=7)
    validate_contracts(events, items)

    u_agg, i_agg = build_feature_store(
        events,
        items,
        fs_users_path=tmp_path / "u.parquet",
        fs_items_path=tmp_path / "i.parquet",
        sqlite_path=tmp_path / "fs.db",
    )
    assert not u_agg.empty
    assert len(i_agg) == len(items)
    assert {"u_events", "u_score", "u_aov", "u_top_category"}.issubset(u_agg.columns)
    assert {"i_events", "i_score", "i_conv_rate", "i_price_bucket"}.issubset(i_agg.columns)


def test_candidate_generation_and_mmr(tmp_path):
    items = generate_catalog(n_variants_per_template=2, seed=11)
    events = generate_events(items, n_users=50, n_days=15, seed=11)
    u_agg, i_agg = build_feature_store(
        events,
        items,
        fs_users_path=tmp_path / "u.parquet",
        fs_items_path=tmp_path / "i.parquet",
        sqlite_path=tmp_path / "fs.db",
    )
    coocc = CooccurrenceIndex().fit(events)
    ann = AnnIndex().fit(items)
    pop = PopularityIndex().fit(i_agg)

    seed_item = items.iloc[0]["item_id"]
    ann_hits = ann.ann_similar(seed_item, k=5)
    assert len(ann_hits) == 5
    assert all(iid != seed_item for iid, _ in ann_hits)

    gen = CandidateGenerator(coocc=coocc, ann=ann, pop=pop)
    cands = gen.generate(user_id="U_COLD_TEST", recent_item=seed_item, k=30, use_case="pdp")
    assert not cands.empty
    assert seed_item not in set(cands["item_id"])

    item_meta = {row["item_id"]: row for row in items.to_dict(orient="records")}
    ranked = [(r.item_id, float(r.fused_cand_score), list(r.sources)) for r in cands.itertuples(index=False)]
    div = mmr_rerank(ranked, ann, item_meta, k=10, max_per_category=3)
    assert len(div) <= 10
    cat_counts = {}
    for iid, _, _ in div:
        cat = item_meta[iid]["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    assert all(cnt <= 3 for cnt in cat_counts.values())


def test_eval_metrics_and_bandit():
    preds = {"u1": ["a", "b", "c"], "u2": ["x", "y", "z"]}
    gt = {"u1": {"b", "d"}, "u2": {"x"}}
    metrics = eval_lists(preds, gt, k=3)
    assert metrics["recall@K"] == 0.75
    assert metrics["ndcg@K"] > 0.5

    sim = simulate_bandit_ab(n_arms=10, n_rounds=300)
    assert sim["thompson_sampling"]["final_ctr"] > 0
    assert len(sim["thompson_sampling"]["curve"]) == 3


def test_pipeline_and_fastapi_endpoints():
    report = run_all()
    assert "hybrid_ml_ranker" in report["offline_metrics"]

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # Personalized home feed
        rec_home = client.get("/recommend", params={"user_id": "U_0001", "k": 8, "use_case": "home"})
        assert rec_home.status_code == 200
        data_home = rec_home.json()
        assert len(data_home["items"]) == 8
        assert data_home["is_cold_user"] is False

        # Cold-start user with category hint
        rec_cold = client.get(
            "/recommend",
            params={"user_id": "U_BRAND_NEW_999", "k": 6, "category_hint": "Audio", "explore": 0.1},
        )
        assert rec_cold.status_code == 200
        assert rec_cold.json()["is_cold_user"] is True
        assert len(rec_cold.json()["items"]) == 6

        # PDP similar items excludes seed item
        seed_id = data_home["items"][0]["item_id"]
        rec_pdp = client.get(
            "/recommend",
            params={"user_id": "U_0001", "recent_item": seed_id, "k": 6, "use_case": "pdp"},
        )
        assert rec_pdp.status_code == 200
        assert all(it["item_id"] != seed_id for it in rec_pdp.json()["items"])

        # Live event ingestion
        ev = client.post("/events", json={"user_id": "U_0001", "item_id": seed_id, "event": "cart"})
        assert ev.status_code == 200
        assert ev.json()["status"] == "recorded"

        # Metrics & catalog endpoints
        assert client.get("/metrics").status_code == 200
        assert client.get("/items").status_code == 200
        assert client.get("/users").status_code == 200
