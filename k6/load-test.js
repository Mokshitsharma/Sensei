// k6 version of scripts/loadtest.py (warm path + cold analysis scenario).
//   SENSEI_RATE_LIMIT_MULTIPLIER=1000 SENSEI_ROLE=api uvicorn api.main:app --port 8000
//   k6 run -e BASE_URL=http://127.0.0.1:8000 --summary-export results/k6-summary.json k6/load-test.js
// Thresholds encode the SLOs in docs/architecture.md.
import http from "k6/http";
import { check } from "k6";

const BASE = __ENV.BASE_URL || "http://127.0.0.1:8000";
const WARM = "HDFCBANK.NS";
const COLD = ["TCS.NS", "INFY.NS", "RELIANCE.NS", "ITC.NS", "SBIN.NS"];

export const options = {
  scenarios: {
    warm: {
      executor: "ramping-vus",
      exec: "warm",
      startVUs: 1,
      stages: [
        { duration: "15s", target: 10 },
        { duration: "30s", target: 50 },
        { duration: "10s", target: 0 },
      ],
    },
    cold: { executor: "per-vu-iterations", exec: "cold", vus: 1, iterations: COLD.length, startTime: "60s" },
  },
  thresholds: {
    "http_req_duration{path:warm}": ["p(95)<500"],
    "http_req_duration{path:cold}": ["p(95)<60000"],
    http_req_failed: ["rate<0.01"],
  },
};

export function setup() {
  http.get(`${BASE}/api/stocks/${WARM}/analysis`, { timeout: "600s" }); // populate cache
}

export function warm() {
  const r = http.get(`${BASE}/api/stocks/${WARM}/analysis`, { tags: { path: "warm" } });
  check(r, { "warm 200": (x) => x.status === 200 });
  const p = http.get(`${BASE}/api/stocks/${WARM}/price`, { tags: { path: "warm" } });
  check(p, { "price 200": (x) => x.status === 200 });
}

export function cold() {
  const t = COLD[__ITER % COLD.length];
  const r = http.get(`${BASE}/api/stocks/${t}/analysis`, { tags: { path: "cold" }, timeout: "600s" });
  check(r, { "cold 200": (x) => x.status === 200 });
}
