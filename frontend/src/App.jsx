import { useEffect, useState } from "react";

const USE_CASES = [
  { id: "home", label: "Home Feed (Personalized)" },
  { id: "pdp", label: 'PDP "Similar Items"' },
  { id: "cart", label: "Cart Cross-Sell" },
  { id: "email", label: 'Email "Because You Viewed..."' },
];

export default function App() {
  const [useCase, setUseCase] = useState("home");
  const [users, setUsers] = useState([]);
  const [catalog, setCatalog] = useState([]);
  const [categories, setCategories] = useState([]);

  const [userId, setUserId] = useState("U_0001");
  const [recentItem, setRecentItem] = useState("");
  const [categoryHint, setCategoryHint] = useState("");
  const [cartItems, setCartItems] = useState(["ITEM_0001"]);
  const [k, setK] = useState(12);
  const [explore, setExplore] = useState(0.1);
  const [exploreStrategy, setExploreStrategy] = useState("epsilon");
  const [mmrLambda, setMmrLambda] = useState(0.75);
  const [maxPerCategory, setMaxPerCategory] = useState(4);

  const [recData, setRecData] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(false);
  const [toast, setToast] = useState("");

  useEffect(() => {
    async function init() {
      const [uRes, iRes, mRes] = await Promise.all([
        fetch("/users?limit=15"),
        fetch("/items?limit=60"),
        fetch("/metrics"),
      ]);
      const uJson = await uRes.json();
      const iJson = await iRes.json();
      const mJson = await mRes.json();

      setUsers(uJson.users || []);
      setCatalog(iJson.items || []);
      setCategories(iJson.categories || []);
      setMetrics(mJson);

      if ((iJson.items || []).length > 0) {
        setRecentItem(iJson.items[0].item_id);
      }
    }
    init().catch(() => {});
  }, []);

  async function fetchRecs(overrideUseCase = useCase) {
    setLoading(true);
    try {
      const params = new URLSearchParams({
        user_id: userId,
        k: String(k),
        explore: String(explore),
        explore_strategy: exploreStrategy,
        use_case: overrideUseCase,
        mmr_lambda: String(mmrLambda),
        max_per_category: String(maxPerCategory),
      });
      if (recentItem && overrideUseCase !== "cart") {
        params.set("recent_item", recentItem);
      }
      if (overrideUseCase === "cart" && cartItems.length > 0) {
        params.set("cart_items", cartItems.join(","));
      }
      if (categoryHint) {
        params.set("category_hint", categoryHint);
      }

      const r = await fetch(`/recommend?${params.toString()}`);
      const json = await r.json();
      setRecData(json);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    fetchRecs(useCase);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [useCase, userId, exploreStrategy, mmrLambda, maxPerCategory, k, cartItems]);

  async function sendEvent(itemId, eventType) {
    const r = await fetch("/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId, item_id: itemId, event: eventType }),
    });
    const res = await r.json();
    if (eventType === "cart" && !cartItems.includes(itemId)) {
      setCartItems((prev) => [...prev, itemId]);
    }
    if (eventType === "view") {
      setRecentItem(itemId);
    }
    setToast(`Recorded "${res.event}" on ${itemId} for ${userId} — posteriors & history updated.`);
    fetchRecs(useCase);
  }

  const recs = recData?.items || [];
  const offlineRows = metrics?.offline_metrics ? Object.entries(metrics.offline_metrics) : [];
  const bandit = metrics?.ab_bandit_simulation;

  return (
    <div className="app-shell">
      <header className="header">
        <div>
          <h1>E-Commerce Product Recommendation Engine</h1>
          <p className="subtitle">
            Hybrid Co-occurrence + TF-IDF/FAISS ANN + ML Ranker + MMR Diversity & Exploration Controls
          </p>
        </div>
        <div className="status-row">
          <span className="pill accent">Ranker: {recData?.ranker_backend || "ml_ranker"}</span>
          <span className="pill accent">ANN: {recData?.ann_backend || "tfidf_ip"}</span>
          <span className="pill">Latency: {recData?.t_ms ?? "-"} ms</span>
          {recData?.is_cold_user ? (
            <span className="pill cold">Cold-Start User Fallback</span>
          ) : (
            <span className="pill">Personalized User</span>
          )}
        </div>
      </header>

      <nav className="tabs">
        {USE_CASES.map((uc) => (
          <button
            key={uc.id}
            className={`tab-btn ${useCase === uc.id ? "active" : ""}`}
            onClick={() => setUseCase(uc.id)}
          >
            {uc.label}
          </button>
        ))}
      </nav>

      <section className="controls-panel">
        <div className="field">
          <label>User Profile</label>
          <select value={userId} onChange={(e) => setUserId(e.target.value)}>
            {users.map((u) => (
              <option key={u.user_id} value={u.user_id}>
                {u.user_id} ({u.u_top_category})
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label>Seed Item (PDP / Email)</label>
          <select value={recentItem} onChange={(e) => setRecentItem(e.target.value)}>
            <option value="">Auto (User History)</option>
            {catalog.map((it) => (
              <option key={it.item_id} value={it.item_id}>
                {it.item_id} — {it.title.slice(0, 32)}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label>Landing Category Hint</label>
          <select value={categoryHint} onChange={(e) => setCategoryHint(e.target.value)}>
            <option value="">None</option>
            {categories.map((cat) => (
              <option key={cat} value={cat}>
                {cat}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label>Exploration Strategy</label>
          <select value={exploreStrategy} onChange={(e) => setExploreStrategy(e.target.value)}>
            <option value="epsilon">ε-Greedy</option>
            <option value="thompson">Thompson Sampling</option>
          </select>
        </div>

        <div className="field">
          <label>Explore Rate: {Math.round(explore * 100)}%</label>
          <input
            type="range"
            min="0"
            max="0.35"
            step="0.05"
            value={explore}
            onChange={(e) => setExplore(Number(e.target.value))}
          />
        </div>

        <div className="field">
          <label>MMR Diversity λ: {mmrLambda.toFixed(2)}</label>
          <input
            type="range"
            min="0.3"
            max="1"
            step="0.05"
            value={mmrLambda}
            onChange={(e) => setMmrLambda(Number(e.target.value))}
          />
        </div>

        <div className="field">
          <label>Max / Category</label>
          <select value={maxPerCategory} onChange={(e) => setMaxPerCategory(Number(e.target.value))}>
            {[2, 3, 4, 5, 8].map((n) => (
              <option key={n} value={n}>
                {n} items
              </option>
            ))}
          </select>
        </div>

        <button className="primary-btn" onClick={() => fetchRecs(useCase)} disabled={loading}>
          {loading ? "Ranking..." : "Refresh Recs"}
        </button>
      </section>

      {useCase === "cart" && (
        <div className="cart-strip">
          <strong>Active Cart Seeds:</strong>
          {cartItems.length === 0 ? (
            <span>Cart is empty — click &quot;Cart&quot; on any product below.</span>
          ) : (
            cartItems.map((cid) => (
              <span key={cid} className="cart-chip">
                {cid}
                <button onClick={() => setCartItems((prev) => prev.filter((x) => x !== cid))}>
                  ✕
                </button>
              </span>
            ))
          )}
        </div>
      )}

      {toast && <div className="toast">{toast}</div>}

      <section className="rec-grid">
        {recs.map((item) => (
          <article key={item.item_id} className="card">
            <div>
              <div className="card-top">
                <span className="cat-badge">{item.category}</span>
                <span className="score-badge">Score {item.score.toFixed(3)}</span>
              </div>
              <h3 className="card-title">{item.title}</h3>
              <div className="card-meta">
                <span>
                  {item.brand} • {item.item_id}
                </span>
                <span className="price">${item.price.toFixed(2)}</span>
              </div>
            </div>

            <div>
              <div className="explanation">{item.explanation}</div>
              <div className="source-row" style={{ marginTop: 8 }}>
                {(item.sources || []).map((src) => (
                  <span key={src} className={`src-tag ${src}`}>
                    {src}
                  </span>
                ))}
              </div>
              <div className="card-actions" style={{ marginTop: 10 }}>
                <button className="act-btn" onClick={() => sendEvent(item.item_id, "view")}>
                  View
                </button>
                <button className="act-btn" onClick={() => sendEvent(item.item_id, "cart")}>
                  + Cart
                </button>
                <button className="act-btn buy" onClick={() => sendEvent(item.item_id, "purchase")}>
                  Buy
                </button>
              </div>
            </div>
          </article>
        ))}
      </section>

      <section className="metrics-grid">
        <div className="panel-box">
          <h2>Offline Evaluation (Test Split @ K={metrics?.k ?? 10})</h2>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Recall@10</th>
                <th>Precision@10</th>
                <th>MAP@10</th>
                <th>NDCG@10</th>
              </tr>
            </thead>
            <tbody>
              {offlineRows.map(([name, m]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{m["recall@K"]}</td>
                  <td>{m["precision@K"]}</td>
                  <td>{m["map@K"]}</td>
                  <td>
                    <strong>{m["ndcg@K"]}</strong>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="panel-box">
          <h2>Online A/B Bandit Simulator ({bandit?.n_rounds ?? 1200} rounds)</h2>
          {bandit && (
            <div className="bar-row">
              {[
                ["Greedy (Exploit Only)", bandit.greedy],
                ["ε-Greedy (10% Explore)", bandit.epsilon_greedy],
                ["Thompson Sampling", bandit.thompson_sampling],
              ].map(([label, stats]) => (
                <div key={label} className="bar-item">
                  <div className="bar-label">
                    <span>{label}</span>
                    <span>
                      CTR {(stats.final_ctr * 100).toFixed(2)}% • Best Arm Share{" "}
                      {(stats.best_arm_share * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${Math.min(
                          100,
                          (stats.final_ctr / Math.max(bandit.oracle_best_ctr, 0.01)) * 100
                        )}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
