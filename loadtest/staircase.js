// Staircase load test: one fixed-rate scenario per tier, so p95/p99 are reported per tier.
// Env: RATES="10,25,50" PLATEAU_S=120 FLAT_RATE=0 FLAT_S=300 WARMUP_RATE=5 URL=http://fraud/predict SCALE_RATE=0 SCALEUP_S=90
import http from 'k6/http';
import { Counter, Rate, Trend } from 'k6/metrics';

const URL = __ENV.URL || 'http://fraud/predict';
const PLATEAU_S = Number(__ENV.PLATEAU_S || 120);
const FLAT_S = Number(__ENV.FLAT_S || 300);
const FLAT_RATE = Number(__ENV.FLAT_RATE || 0);

// "warmup" is the baseline for the 2x p95 rule.
const tiers = [{ name: 'warmup', rate: Number(__ENV.WARMUP_RATE || 5), seconds: PLATEAU_S }];
(__ENV.RATES || '10,25,50').split(',').forEach((r) => tiers.push({ name: `rps${r}`, rate: Number(r), seconds: PLATEAU_S }));
if (FLAT_RATE > 0) tiers.push({ name: `flat${FLAT_RATE}`, rate: FLAT_RATE, seconds: FLAT_S });
// Autoscaling test: same rate, judged as scale-up (window A) then steady state (window B).
const SCALE_RATE = Number(__ENV.SCALE_RATE || 0);
if (SCALE_RATE > 0) {
  tiers.push({ name: `scaleup${SCALE_RATE}`, rate: SCALE_RATE, seconds: Number(__ENV.SCALEUP_S || 90), window: 'A' });
  tiers.push({ name: `steady${SCALE_RATE}`, rate: SCALE_RATE, seconds: 180, window: 'B' });
}

// Latency counts successful (200) requests only; 503 is intentional shedding.
// Up to KNEE_RPS no shedding is allowed; above it up to 55% with at least 180 successful rps.
const KNEE_RPS = 100;

function degraded(t, baselineP95) {
  const why = [];
  // Without a single success p95/p99 read 0 and would pass.
  if (t.goodput === 0) why.push('no successful requests');
  if (t.p95 > 100) why.push('p95>100ms');
  if (t.p99 > 250) why.push('p99>250ms');
  // The 2x rule finds the knee, so it does not apply to overload tiers.
  if (t.rate <= KNEE_RPS && t.p95 > 2 * baselineP95 && t.p95 > 20) why.push('p95>2x baseline');
  // Window A has no limit on unplanned failures (reported only).
  if (t.window !== 'A' && t.unplanned > 0.001) why.push('unplanned>0.1%');
  if (t.window === 'A') {
    if (t.shed > 0.55) why.push('503>55%');
  } else if (t.window === 'B') {
    if (t.shed > 0.001) why.push('503>0.1%');
    if (t.goodput < t.rate * 0.995) why.push('goodput low');
  } else if (t.rate <= KNEE_RPS) {
    if (t.shed > 0.001) why.push('503>0.1%');
  } else {
    if (t.shed > 0.55) why.push('503>55%');
    if (t.goodput < Math.min(180, t.rate * 0.999)) why.push('goodput low');
  }
  return why;
}

// Self-check of the rule, runs on every start.
const ok = { rate: 100, p95: 10, p99: 30, shed: 0, unplanned: 0, goodput: 100 };
[
  [ok, 0], // 2x baseline but under the 20 ms floor
  [{ ...ok, p95: 25 }, 1],
  [{ ...ok, shed: 0.002 }, 1],
  [{ ...ok, rate: 400, p95: 90, shed: 0.5, goodput: 200 }, 0], // no 2x rule above the knee
  [{ ...ok, rate: 400, shed: 0.6, goodput: 160 }, 2],
  [{ ...ok, rate: 400, window: 'A', shed: 0.5, unplanned: 0.1, goodput: 100 }, 0],
  [{ ...ok, rate: 400, window: 'B', shed: 0.002, unplanned: 0.002, goodput: 390 }, 3],
  [{ ...ok, rate: 400, window: 'A', p95: 0, p99: 0, unplanned: 1, goodput: 0 }, 1], // total outage
].forEach(([t, want], i) => {
  const got = degraded(t, 5);
  if (got.length !== want) throw new Error(`degraded() self-check ${i}: ${got}`);
});

const okDuration = new Trend('ok_duration', true);
const okCount = new Counter('ok_reqs');
const shedRate = new Rate('shed');
const unplannedRate = new Rate('unplanned');
const slowConnectRate = new Rate('slow_connect');
// The caller gives up connecting after this. k6 has no connect timeout, so it is only counted, not aborted.
const CONNECT_TIMEOUT_MS = 100;

const scenarios = {};
const thresholds = {};
let start = 0;
for (const t of tiers) {
  scenarios[t.name] = {
    executor: 'constant-arrival-rate',
    rate: t.rate,
    timeUnit: '1s',
    duration: `${t.seconds}s`,
    startTime: `${start}s`,
    preAllocatedVUs: Math.max(20, t.rate),
    maxVUs: Math.max(50, t.rate * 2),
    gracefulStop: '0s',
  };
  start += t.seconds;
  // Always-true thresholds: they only make k6 keep a separate metric per scenario.
  thresholds[`ok_duration{scenario:${t.name}}`] = ['max>=0'];
  thresholds[`ok_reqs{scenario:${t.name}}`] = ['count>=0'];
  thresholds[`shed{scenario:${t.name}}`] = ['rate>=0'];
  thresholds[`unplanned{scenario:${t.name}}`] = ['rate>=0'];
  thresholds[`slow_connect{scenario:${t.name}}`] = ['rate>=0'];
  thresholds[`http_reqs{scenario:${t.name}}`] = ['count>=0'];
  thresholds[`dropped_iterations{scenario:${t.name}}`] = ['count>=0'];
}

export const options = {
  noConnectionReuse: true,
  discardResponseBodies: true,
  summaryTrendStats: ['p(95)', 'p(99)', 'max'],
  scenarios,
  thresholds,
};

const body = { Time: 0, Amount: 1 };
for (let i = 1; i <= 28; i++) body[`V${i}`] = 0;
const payload = JSON.stringify(body);

export function setup() {
  console.log('LOAD_START'); // run.ps1 aligns its samples to this line
}

export default function () {
  const r = http.post(URL, payload, { headers: { 'Content-Type': 'application/json' }, timeout: '5s' });
  const slow = r.timings.connecting > CONNECT_TIMEOUT_MS;
  if (r.status === 200 && !slow) {
    // duration alone leaves out connection setup, which hides TCP retries.
    okDuration.add(r.timings.blocked + r.timings.connecting + r.timings.duration);
    okCount.add(1);
  }
  slowConnectRate.add(slow);
  shedRate.add(r.status === 503 && !slow);
  unplannedRate.add(slow || (r.status !== 200 && r.status !== 503));
}

export function handleSummary(data) {
  const m = (metric, name) => (data.metrics[`${metric}{scenario:${name}}`] || { values: {} }).values;
  const baseline = m('ok_duration', 'warmup')['p(95)'];
  const rows = ['tier,target_rps,requests,dropped,goodput_rps,p95_ok_ms,p99_ok_ms,shed_rate,unplanned_rate,slow_connect_rate,verdict'];
  for (const t of tiers) {
    const d = m('ok_duration', t.name);
    const r = {
      rate: t.rate,
      window: t.window,
      p95: d['p(95)'] || 0,
      p99: d['p(99)'] || 0,
      shed: m('shed', t.name).rate || 0,
      unplanned: m('unplanned', t.name).rate || 0,
      goodput: (m('ok_reqs', t.name).count || 0) / t.seconds,
    };
    const dropped = m('dropped_iterations', t.name).count || 0;
    const why = degraded(r, baseline);
    // Dropped iterations mean the target rate was never offered.
    if (dropped > 0) why.unshift('INVALID: k6 dropped requests');
    rows.push([
      t.name,
      t.rate,
      m('http_reqs', t.name).count,
      dropped,
      r.goodput.toFixed(1),
      r.p95.toFixed(1),
      r.p99.toFixed(1),
      r.shed.toFixed(4),
      r.unplanned.toFixed(4),
      (m('slow_connect', t.name).rate || 0).toFixed(4),
      why.join(' + ') || 'pass',
    ].join(','));
  }
  return { stdout: `SUMMARY\n${rows.join('\n')}\n` };
}
