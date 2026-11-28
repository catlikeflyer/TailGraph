import React, { useEffect, useId, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  FastForward,
  Globe,
  Layers,
  Plane,
  Radio,
  Rewind,
  RotateCcw,
  Search,
  ShieldCheck,
} from 'lucide-react';
import {
  getCatalog,
  getChainRisk,
  getFlightRisk,
  getHubCongestion,
  stepReplayClock,
} from './api';
import type {
  CatalogResponse,
  ChainRiskResponse,
  DataSourceMode,
  FlightRiskResponse,
  HubCongestionResponse,
  LegRiskScore,
  RiskTier,
  SlackStatus,
} from './types';

const FEATURE_LABELS: Record<string, string> = {
  prev_leg_arr_delay_min: 'Prev Leg Arrival Delay (min)',
  turnaround_slack_min: 'Scheduled Turnaround Slack (min)',
  effective_slack_min: 'Effective Slack (sched_dep − prev_est_arr)',
  leg_number_of_day: 'Rotation Leg # of Day',
  origin_inbound_delay_rate_1h: 'Origin 1h Inbound Delay Rate',
  origin_congestion_ratio: 'Origin Congestion Ratio (vs median)',
  dest_congestion_ratio: 'Dest Congestion Ratio (vs median)',
  sched_block_min: 'Scheduled Block Duration (min)',
  hour_of_day: 'Departure Hour (UTC)',
  day_of_week: 'Day of Week (ISO 1–7)',
};

function formatUtcHm(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${String(d.getUTCHours()).padStart(2, '0')}:${String(d.getUTCMinutes()).padStart(2, '0')} UTC`;
}

function formatSignedMin(val: number): string {
  const rounded = Math.round(val);
  if (rounded > 0) return `+${rounded}m`;
  return `${rounded}m`;
}

function computeIntervalVars(p10: number, p50: number, p90: number): React.CSSProperties {
  // Map delay scale [-25 min, +95 min] -> [0%, 100%]
  const minDomain = -25;
  const maxDomain = 95;
  const span = maxDomain - minDomain;
  const toPct = (v: number) => Math.max(0, Math.min(100, ((v - minDomain) / span) * 100));

  const left = toPct(p10);
  const right = toPct(p90);
  const med = toPct(p50);

  return {
    '--bar-left': `${left.toFixed(1)}%`,
    '--bar-width': `${Math.max(2.5, right - left).toFixed(1)}%`,
    '--p50-left': `${med.toFixed(1)}%`,
    '--zero-left': `${toPct(0).toFixed(1)}%`,
    '--dot15-left': `${toPct(15).toFixed(1)}%`,
  } as React.CSSProperties;
}

function riskBadgeMeta(tier: RiskTier): { label: string; className: string; barColor: string } {
  switch (tier) {
    case 'severe':
      return {
        label: 'Severe Cascade',
        className: 'bg-rose-50 text-rose-800 border-rose-200',
        barColor: 'bg-rose-500/30 border-rose-500',
      };
    case 'high':
      return {
        label: 'High Risk',
        className: 'bg-amber-50 text-amber-900 border-amber-200',
        barColor: 'bg-amber-500/30 border-amber-500',
      };
    case 'moderate':
      return {
        label: 'Elevated',
        className: 'bg-sky-50 text-sky-900 border-sky-200',
        barColor: 'bg-sky-500/30 border-sky-500',
      };
    default:
      return {
        label: 'Nominal',
        className: 'bg-emerald-50 text-emerald-900 border-emerald-200',
        barColor: 'bg-emerald-500/30 border-emerald-500',
      };
  }
}

function slackBadgeMeta(status: SlackStatus): { label: string; className: string } {
  if (status === 'deficit') {
    return {
      label: 'Slack Deficit',
      className: 'bg-rose-50 text-rose-800 border-rose-200',
    };
  }
  if (status === 'tight') {
    return {
      label: 'Tight Buffer',
      className: 'bg-amber-50 text-amber-900 border-amber-200',
    };
  }
  return {
    label: 'Healthy Slack',
    className: 'bg-emerald-50 text-emerald-900 border-emerald-200',
  };
}

export default function App() {
  const modeSwitchId = useId();
  const searchInputId = useId();
  const searchHelpId = useId();
  const searchInputRef = useRef<HTMLInputElement>(null);

  const [mode, setMode] = useState<DataSourceMode>('replay');
  const [clockUtc, setClockUtc] = useState<string | undefined>(undefined);
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [chain, setChain] = useState<ChainRiskResponse | null>(null);
  const [hub, setHub] = useState<HubCongestionResponse | null>(null);
  const [flightInspector, setFlightInspector] = useState<FlightRiskResponse | null>(null);
  const [selectedLegIdx, setSelectedLegIdx] = useState<number>(1);

  const [activeTail, setActiveTail] = useState<string>('XA-AMX');
  const [activeHub, setActiveHub] = useState<string>('MEX');
  const [query, setQuery] = useState<string>('');
  const [searchError, setSearchError] = useState<string | null>(null);
  const [statusAnnouncement, setStatusAnnouncement] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(true);
  const [stepping, setStepping] = useState<boolean>(false);
  const [fleetCounts, setFleetCounts] = useState<{ landed: number; enRoute: number; scheduled: number } | null>(
    null,
  );

  // Conditionally load `input-switch-polyfill` only when native `<input type="checkbox" switch>` is unsupported
  useEffect(() => {
    if (typeof HTMLInputElement !== 'undefined' && !('switch' in HTMLInputElement.prototype)) {
      import('input-switch-polyfill');
    }
  }, []);

  // Load catalog + active tail chain + active hub congestion
  useEffect(() => {
    let cancelled = false;
    async function loadDashboard() {
      setLoading(true);
      try {
        const [catData, chainData, hubData] = await Promise.all([
          getCatalog(mode, mode === 'replay' ? clockUtc : undefined),
          getChainRisk(activeTail, mode, activeHub, mode === 'replay' ? clockUtc : undefined),
          getHubCongestion(activeHub, mode, mode === 'replay' ? clockUtc : undefined),
        ]);
        if (cancelled) return;
        setCatalog(catData);
        setChain(chainData);
        setHub(hubData);
        if (mode === 'replay' && !clockUtc) {
          setClockUtc(catData.reference_clock_utc);
        }
        const defaultIdx = Math.min(1, Math.max(0, chainData.legs.length - 1));
        setSelectedLegIdx(defaultIdx);
        const legFlight = chainData.legs[defaultIdx]?.flight_id;
        if (legFlight) {
          const flDetail = await getFlightRisk(
            legFlight,
            mode,
            activeHub,
            mode === 'replay' ? (clockUtc ?? catData.reference_clock_utc) : undefined,
          );
          if (!cancelled) setFlightInspector(flDetail);
        }
      } catch (err) {
        if (!cancelled) {
          setSearchError(err instanceof Error ? err.message : 'Unable to load rotation graph.');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    loadDashboard();
    return () => {
      cancelled = true;
    };
  }, [mode, activeTail, activeHub, clockUtc]);

  async function handleSelectLeg(idx: number, leg: LegRiskScore) {
    setSelectedLegIdx(idx);
    try {
      const detail = await getFlightRisk(
        leg.flight_id,
        mode,
        activeHub,
        mode === 'replay' ? clockUtc : undefined,
      );
      setFlightInspector(detail);
      setStatusAnnouncement(`Inspecting leg ${leg.leg_number}: flight ${leg.flight_id}`);
    } catch {
      // Keep local leg selection even if secondary call fails
    }
  }

  async function handleSearchSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const raw = query.trim().toUpperCase();
    if (!raw) {
      setSearchError('Enter a tail registration (e.g., XA-AMX, N841TG), flight (AM680), or hub IATA (MEX, ICN, LHR).');
      searchInputRef.current?.focus();
      return;
    }
    setSearchError(null);

    // 1. Check 3-letter IATA hub code first if exact 3 letters
    if (/^[A-Z]{3}$/.test(raw)) {
      try {
        const hubResp = await getHubCongestion(raw, mode, mode === 'replay' ? clockUtc : undefined);
        setHub(hubResp);
        setActiveHub(raw);
        if (hubResp.departures.length > 0) {
          setActiveTail(hubResp.departures[0].tail_num);
        }
        setStatusAnnouncement(`Loaded hub congestion for ${raw}`);
        return;
      } catch {
        // Fall through to tail or flight lookup
      }
    }

    // 2. Try aircraft tail chain lookup
    try {
      const chainResp = await getChainRisk(raw, mode, activeHub, mode === 'replay' ? clockUtc : undefined);
      setChain(chainResp);
      setActiveTail(chainResp.tail_num);
      const nextHub = chainResp.legs[0]?.dest || activeHub;
      setActiveHub(nextHub);
      setStatusAnnouncement(`Loaded rotation chain for aircraft ${chainResp.tail_num}`);
      return;
    } catch {
      // Fall through to flight ID lookup
    }

    // 3. Try flight number risk lookup (`/api/flight/{flight_id}/risk`)
    try {
      const flResp = await getFlightRisk(raw, mode, activeHub, mode === 'replay' ? clockUtc : undefined);
      setFlightInspector(flResp);
      setActiveTail(flResp.tail_num);
      setActiveHub(flResp.target_leg.origin);
      const chainResp = await getChainRisk(
        flResp.tail_num,
        mode,
        flResp.target_leg.origin,
        mode === 'replay' ? clockUtc : undefined,
      );
      setChain(chainResp);
      const targetIdx = chainResp.legs.findIndex((l) => l.flight_id === flResp.flight_id);
      if (targetIdx >= 0) setSelectedLegIdx(targetIdx);
      setStatusAnnouncement(`Loaded flight ${flResp.flight_id} on tail ${flResp.tail_num}`);
    } catch {
      setSearchError(
        `No tail, flight, or hub matched "${raw}". Try XA-AMX, HL7644, G-XWBA, N841TG, AM680, MEX, ICN, or LHR.`,
      );
      searchInputRef.current?.focus();
    }
  }

  async function handleStepClock(stepMinutes: number, reset = false) {
    setStepping(true);
    setSearchError(null);
    try {
      const resp = await stepReplayClock({
        step_minutes: stepMinutes,
        current_clock_utc: clockUtc,
        reset,
        tail_num: activeTail,
        hub_iata: activeHub,
      });
      setClockUtc(resp.reference_clock_utc);
      setFleetCounts({
        landed: resp.landed_flights,
        enRoute: resp.en_route_flights,
        scheduled: resp.scheduled_flights,
      });
      if (resp.chain) setChain(resp.chain);
      if (resp.hub) setHub(resp.hub);
      setStatusAnnouncement(`Simulation clock updated to ${formatUtcHm(resp.reference_clock_utc)}`);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Unable to advance replay clock.');
    } finally {
      setStepping(false);
    }
  }

  const selectedLeg: LegRiskScore | null = chain?.legs[selectedLegIdx] ?? chain?.legs[0] ?? null;

  return (
    <div className="min-h-screen flex flex-col">
      {/* Live polite status region for screen readers */}
      <div role="status" aria-live="polite" className="sr-only">
        {statusAnnouncement}
      </div>

      {/* Top Navigation & Mode Switcher */}
      <header className="sticky top-0 z-20 bg-white/85 backdrop-blur-md border-b border-black/[0.07]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-[#1d1d1f] text-white flex items-center justify-center shadow-xs">
              <Plane className="w-4 h-4" aria-hidden="true" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-[#1d1d1f] leading-tight">
                TailGraph
              </h1>
              <p className="text-xs text-[#515154]">
                Trained on US BTS · Route-Agnostic Global Rotation Risk
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-neutral-100 text-[#515154] border border-black/[0.06]">
              {mode === 'live' ? (
                <Radio className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
              ) : (
                <Clock className="w-3.5 h-3.5 text-[#0071e3]" aria-hidden="true" />
              )}
              {chain?.provider_label ?? 'Loading feed…'}
            </span>

            <div className="flex items-center gap-2.5 px-3 py-1.5 rounded-xl bg-[#f5f5f7] border border-black/[0.07]">
              <input
                id={modeSwitchId}
                name="global_live_mode"
                type="checkbox"
                checked={mode === 'live'}
                onChange={(e) => {
                  const nextMode: DataSourceMode = e.target.checked ? 'live' : 'replay';
                  setMode(nextMode);
                  setStatusAnnouncement(
                    nextMode === 'live' ? 'Switched to Global Live Mode' : 'Switched to Replay Mode',
                  );
                }}
                {...({ switch: '' } as Record<string, unknown>)}
              />
              <label htmlFor={modeSwitchId} className="text-sm font-medium text-[#1d1d1f] cursor-pointer select-none">
                Global Live Mode
              </label>
            </div>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6">
        {/* Search & Quick Presets */}
        <section aria-label="Search and quick rotation presets" className="bg-white rounded-2xl p-5 border border-black/[0.07] shadow-2xs space-y-4">
          <search>
            <form action="/search" method="GET" onSubmit={handleSearchSubmit} noValidate className="space-y-2">
              <label htmlFor={searchInputId} className="block text-sm font-medium text-[#1d1d1f]">
                Inspect tail registration, flight number, or global airport hub
              </label>
              <div className="flex flex-col sm:flex-row gap-2.5">
                <div className="relative flex-1">
                  <Search
                    className="w-4 h-4 text-neutral-500 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
                    aria-hidden="true"
                  />
                  <input
                    ref={searchInputRef}
                    id={searchInputId}
                    name="q"
                    type="search"
                    value={query}
                    onChange={(e) => {
                      setQuery(e.target.value);
                      if (searchError) setSearchError(null);
                    }}
                    aria-invalid={searchError ? 'true' : undefined}
                    aria-describedby={searchHelpId}
                    autoCorrect="off"
                    autoCapitalize="none"
                    spellCheck={false}
                    enterKeyHint="search"
                    placeholder="e.g., XA-AMX, HL7644, G-XWBA, N841TG, AM680, MEX, ICN, LHR"
                    className="search-field-input w-full pl-10 pr-4 rounded-xl bg-[#f5f5f7] border border-neutral-400 text-[#1d1d1f] placeholder:text-neutral-500 transition"
                  />
                </div>
                <button
                  type="submit"
                  disabled={loading}
                  className="tap-target px-6 rounded-xl bg-[#0071e3] hover:bg-[#0062c4] text-white font-medium text-sm transition cursor-pointer disabled:opacity-60"
                >
                  Inspect
                </button>
              </div>
              <p
                id={searchHelpId}
                className={`text-xs ${searchError ? 'text-rose-700 font-medium' : 'text-[#515154]'}`}
              >
                {searchError ??
                  'Trained exclusively on scale-invariant US BTS turnaround & congestion ratios — zero airport or carrier IDs.'}
              </p>
            </form>
          </search>

          {/* Showcase Tails + Global Hub Switcher */}
          <div className="pt-2 border-t border-black/[0.05] flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs font-medium text-[#515154] mr-1">Rotations:</span>
              {(catalog?.featured_tails ?? []).map((ft) => {
                const isSelected = ft.tail_num === activeTail;
                return (
                  <button
                    key={ft.tail_num}
                    type="button"
                    onClick={() => {
                      setActiveTail(ft.tail_num);
                      setActiveHub(ft.primary_hub);
                      setSearchError(null);
                    }}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer border ${
                      isSelected
                        ? 'bg-[#1d1d1f] text-white border-[#1d1d1f]'
                        : 'bg-[#f5f5f7] text-[#1d1d1f] border-transparent hover:border-neutral-300'
                    }`}
                  >
                    {ft.tail_num} · {ft.primary_hub}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs font-medium text-[#515154] mr-1 inline-flex items-center gap-1">
                <Globe className="w-3.5 h-3.5" aria-hidden="true" /> Hubs:
              </span>
              {(catalog?.supported_hubs ?? ['MEX', 'ICN', 'LHR', 'NRT', 'YYZ', 'ORD', 'ATL']).map((iata) => {
                const isHub = iata === activeHub;
                return (
                  <button
                    key={iata}
                    type="button"
                    onClick={() => {
                      setActiveHub(iata);
                      setSearchError(null);
                    }}
                    className={`px-2.5 py-1 rounded-lg text-xs font-semibold tabular-nums transition cursor-pointer border ${
                      isHub
                        ? 'bg-[#0071e3] text-white border-[#0071e3]'
                        : 'bg-white text-[#515154] border-black/[0.1] hover:border-neutral-400'
                    }`}
                  >
                    {iata}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Replay Clock Controls (visible in Replay Mode) */}
        {mode === 'replay' && chain && (
          <section
            aria-label="Disruption day replay clock"
            className="bg-white rounded-2xl px-5 py-3.5 border border-black/[0.07] shadow-2xs flex flex-wrap items-center justify-between gap-4"
          >
            <div className="flex flex-wrap items-center gap-4">
              <div className="flex items-center gap-2">
                <Clock className="w-4 h-4 text-[#0071e3]" aria-hidden="true" />
                <span className="text-xs uppercase tracking-wider font-semibold text-[#515154]">
                  Replay Clock
                </span>
                <span className="text-base font-semibold tabular-nums text-[#1d1d1f]">
                  {formatUtcHm(chain.reference_clock_utc)}
                </span>
              </div>
              {fleetCounts && (
                <div className="flex items-center gap-3 text-xs text-[#515154] tabular-nums">
                  <span>{fleetCounts.landed} landed</span>
                  <span>·</span>
                  <span>{fleetCounts.enRoute} en route</span>
                  <span>·</span>
                  <span>{fleetCounts.scheduled} scheduled</span>
                </div>
              )}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={stepping}
                onClick={() => handleStepClock(-90, false)}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium bg-[#f5f5f7] hover:bg-neutral-200/80 text-[#1d1d1f] transition cursor-pointer disabled:opacity-50"
              >
                <Rewind className="w-3.5 h-3.5" aria-hidden="true" />
                −90m
              </button>
              <button
                type="button"
                disabled={stepping}
                onClick={() => handleStepClock(90, false)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold bg-[#1d1d1f] hover:bg-neutral-800 text-white transition cursor-pointer disabled:opacity-50"
              >
                <FastForward className="w-3.5 h-3.5" aria-hidden="true" />
                Step +90m
              </button>
              <button
                type="button"
                disabled={stepping}
                onClick={() => handleStepClock(0, true)}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium bg-white border border-black/[0.12] hover:bg-neutral-50 text-[#515154] transition cursor-pointer disabled:opacity-50"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                Reset
              </button>
            </div>
          </section>
        )}

        {/* Aircraft Rotation Timeline (`Leg 1 -> Leg 2 -> Leg 3`) */}
        {chain && (
          <section aria-labelledby="rotation-heading" className="bg-white rounded-2xl p-5 sm:p-6 border border-black/[0.07] shadow-2xs space-y-5">
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-4 border-b border-black/[0.06]">
              <div>
                <div className="flex flex-wrap items-center gap-2.5">
                  <h2 id="rotation-heading" className="text-xl font-semibold tracking-tight text-[#1d1d1f] tabular-nums">
                    Tail {chain.tail_num}
                  </h2>
                  <span className="px-2.5 py-0.5 rounded-md text-xs font-medium bg-[#f5f5f7] text-[#515154]">
                    {chain.carrier} · {chain.aircraft_type}
                  </span>
                  <span className="px-2.5 py-0.5 rounded-md text-xs font-medium bg-blue-50 text-[#0071e3]">
                    {chain.total_legs} Legs
                  </span>
                </div>
                <p className="text-sm text-[#515154] mt-1">{chain.headline}</p>
              </div>

              <dl className="grid grid-cols-3 gap-4 sm:gap-6 text-right tabular-nums">
                <div>
                  <dt className="text-xs text-[#515154]">Peak P(&gt;15m)</dt>
                  <dd className="text-lg font-semibold text-[#1d1d1f]">
                    {Math.round(chain.max_prob_delay_15 * 100)}%
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-[#515154]">Peak P(&gt;45m)</dt>
                  <dd className="text-lg font-semibold text-[#1d1d1f]">
                    {Math.round(chain.max_prob_delay_45 * 100)}%
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-[#515154]">Slack Absorbed</dt>
                  <dd className="text-lg font-semibold text-emerald-700">
                    {Math.round(chain.total_slack_absorbed_min)}m
                  </dd>
                </div>
              </dl>
            </div>

            {/* Horizontal Leg Chain with Turnaround Slack Connectors */}
            <div className="overflow-x-auto pb-2">
              <ol className="flex items-stretch gap-3 min-w-max">
                {chain.legs.map((leg, idx) => {
                  const isSelected = idx === selectedLegIdx;
                  const riskMeta = riskBadgeMeta(leg.risk_tier);
                  const slackMeta = slackBadgeMeta(leg.slack_status);
                  const barVars = computeIntervalVars(leg.p10_delay_min, leg.p50_delay_min, leg.p90_delay_min);

                  return (
                    <li key={leg.flight_id} className="flex items-center gap-3">
                      {idx > 0 && (
                        <div
                          className="w-36 shrink-0 rounded-xl bg-[#f5f5f7] border border-black/[0.06] p-3 flex flex-col justify-center items-center text-center space-y-1.5"
                          aria-label={`Turnaround before Leg ${leg.leg_number}`}
                        >
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold border ${slackMeta.className}`}
                          >
                            {leg.slack_status === 'deficit' ? (
                              <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                            ) : (
                              <CheckCircle2 className="w-3 h-3" aria-hidden="true" />
                            )}
                            {slackMeta.label}
                          </span>
                          <div className="text-xs font-semibold text-[#1d1d1f] tabular-nums">
                            {Math.round(leg.effective_slack_min)}m eff slack
                          </div>
                          <div className="text-[11px] text-[#515154] tabular-nums">
                            {Math.round(leg.turnaround_slack_min)}m sched · {Math.round(leg.absorbed_delay_min)}m absorbed
                          </div>
                          <ArrowRight className="w-3.5 h-3.5 text-neutral-400" aria-hidden="true" />
                        </div>
                      )}

                      <button
                        type="button"
                        onClick={() => handleSelectLeg(idx, leg)}
                        aria-pressed={isSelected}
                        className={`w-72 text-left rounded-2xl p-4 transition cursor-pointer border flex flex-col justify-between space-y-3.5 ${
                          isSelected
                            ? 'bg-white border-[#0071e3] ring-2 ring-[#0071e3]/20 shadow-sm'
                            : 'bg-[#fafafa] hover:bg-white border-black/[0.08]'
                        }`}
                      >
                        <div className="space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold uppercase tracking-wider text-[#515154]">
                              Leg {leg.leg_number} · {leg.flight_id}
                            </span>
                            <span
                              className={`px-2 py-0.5 rounded-full text-[11px] font-semibold border ${riskMeta.className}`}
                            >
                              {leg.status === 'landed' ? 'Landed' : riskMeta.label}
                            </span>
                          </div>

                          <div className="flex items-baseline justify-between">
                            <div className="text-lg font-semibold text-[#1d1d1f] flex items-center gap-1.5">
                              <span>{leg.origin}</span>
                              <ArrowRight className="w-4 h-4 text-neutral-400" aria-hidden="true" />
                              <span>{leg.dest}</span>
                            </div>
                            <span className="text-xs font-medium text-[#515154] capitalize">
                              {leg.status.replace('_', ' ')}
                            </span>
                          </div>

                          <div className="text-xs text-[#515154] tabular-nums flex justify-between">
                            <span>Dep {formatUtcHm(leg.sched_dep_utc)}</span>
                            <span>Arr {formatUtcHm(leg.sched_arr_utc)}</span>
                          </div>
                        </div>

                        {/* Calibrated Conformal Delay Bar (p10 - p50 - p90) */}
                        <div className="space-y-1.5 pt-2 border-t border-black/[0.06]" style={barVars}>
                          <div className="flex items-center justify-between text-xs tabular-nums">
                            <span className="text-[#515154]">
                              p50:{' '}
                              <strong className="text-[#1d1d1f] font-semibold">
                                {formatSignedMin(leg.p50_delay_min)}
                              </strong>
                            </span>
                            <span className="text-[#515154]">
                              80% CQR: [{formatSignedMin(leg.p10_delay_min)}, {formatSignedMin(leg.p90_delay_min)}]
                            </span>
                          </div>

                          <div
                            className="relative h-3 rounded-full bg-neutral-200/80 overflow-hidden"
                            role="img"
                            aria-label={`Predicted delay median ${formatSignedMin(leg.p50_delay_min)}, calibrated range ${formatSignedMin(leg.p10_delay_min)} to ${formatSignedMin(leg.p90_delay_min)}`}
                          >
                            {/* 0m on-time hairline */}
                            <div className="cqr-zero-line absolute top-0 bottom-0 w-px bg-neutral-500/60" />
                            {/* +15m DOT threshold hairline */}
                            <div className="cqr-dot15-line absolute top-0 bottom-0 w-px bg-rose-500/50" />
                            {/* Calibrated [p10, p90] span */}
                            <div
                              className={`cqr-range-fill absolute top-0.5 bottom-0.5 rounded-full border ${riskMeta.barColor}`}
                            />
                            {/* Median p50 pin */}
                            <div className="cqr-median-pin absolute top-0 bottom-0 w-1 -ml-0.5 rounded-full bg-[#1d1d1f]" />
                          </div>

                          <div className="flex items-center justify-between text-[11px] text-[#515154] tabular-nums pt-0.5">
                            <span>P(&gt;15m): {Math.round(leg.prob_delay_15 * 100)}%</span>
                            <span>P(&gt;45m): {Math.round(leg.prob_delay_45 * 100)}%</span>
                          </div>
                        </div>
                      </button>
                    </li>
                  );
                })}
              </ol>
            </div>
          </section>
        )}

        {/* Two-Column Detail Grid: Selected Leg Route-Agnostic Features + Global Hub Congestion */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left: Selected Leg Feature Vector & Cascade Blast Radius */}
          <article
            aria-labelledby="leg-inspector-heading"
            className="lg:col-span-6 bg-white rounded-2xl p-5 sm:p-6 border border-black/[0.07] shadow-2xs space-y-4"
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 id="leg-inspector-heading" className="text-base font-semibold text-[#1d1d1f]">
                  {selectedLeg
                    ? `Leg ${selectedLeg.leg_number} Inspector · ${selectedLeg.flight_id} (${selectedLeg.origin} → ${selectedLeg.dest})`
                    : 'Leg Feature Inspector'}
                </h2>
                <p className="text-xs text-[#515154] mt-0.5">
                  Exact 10 scale-invariant features fed into native LightGBM <code>model.txt</code>
                </p>
              </div>
              <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-50 text-emerald-800 border border-emerald-200">
                <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
                Zero ID Leakage
              </span>
            </div>

            {selectedLeg && (
              <>
                <dl className="divide-y divide-black/[0.05] text-sm">
                  {Object.entries(selectedLeg.features).map(([key, val]) => (
                    <div key={key} className="py-2 flex items-center justify-between gap-4 tabular-nums">
                      <dt className="text-[#515154] text-xs sm:text-sm">
                        {FEATURE_LABELS[key] ?? key}
                      </dt>
                      <dd className="font-semibold text-[#1d1d1f]">
                        {key.includes('rate')
                          ? `${(val * 100).toFixed(1)}%`
                          : key.includes('ratio')
                            ? `${val.toFixed(2)}×`
                            : Number.isInteger(val)
                              ? val
                              : val.toFixed(1)}
                      </dd>
                    </div>
                  ))}
                </dl>

                {flightInspector && flightInspector.flight_id === selectedLeg.flight_id && (
                  <div className="rounded-xl bg-[#f5f5f7] p-3.5 text-xs text-[#515154] space-y-1">
                    <div className="font-semibold text-[#1d1d1f]">
                      Rotation Blast Radius (<code>/api/flight/{flightInspector.flight_id}/risk</code>)
                    </div>
                    <p>
                      Upstream completed/prior legs: <strong>{flightInspector.upstream_legs.length}</strong> ·
                      Downstream dependent legs at risk:{' '}
                      <strong>{flightInspector.downstream_legs.length}</strong>
                      {flightInspector.downstream_legs.length > 0 &&
                        ` (${flightInspector.downstream_legs.map((d) => `${d.flight_id} → ${d.dest}`).join(', ')})`}
                    </p>
                  </div>
                )}
              </>
            )}
          </article>

          {/* Right: Hub Congestion & 1-Hour Bank Monitor */}
          <article
            aria-labelledby="hub-monitor-heading"
            className="lg:col-span-6 bg-white rounded-2xl p-5 sm:p-6 border border-black/[0.07] shadow-2xs space-y-4"
          >
            {hub ? (
              <>
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h2 id="hub-monitor-heading" className="text-base font-semibold text-[#1d1d1f]">
                      Hub Congestion Monitor · {hub.iata}
                    </h2>
                    <p className="text-xs text-[#515154] mt-0.5">
                      Rolling 1-hour scheduled bank density &amp; inbound arrival delay cascade
                    </p>
                  </div>
                  <span className="px-2.5 py-1 rounded-full text-xs font-semibold tabular-nums bg-[#f5f5f7] text-[#1d1d1f]">
                    {hub.active_tails_count} active tails
                  </span>
                </div>

                <dl className="grid grid-cols-3 gap-3">
                  <div className="rounded-xl bg-[#f5f5f7] p-3 tabular-nums">
                    <dt className="text-xs text-[#515154]">Congestion Ratio</dt>
                    <dd className="text-lg font-semibold text-[#1d1d1f] mt-0.5">
                      {hub.congestion_ratio.toFixed(2)}×
                    </dd>
                    <dd className="text-[11px] text-[#515154]">
                      {hub.current_1h_movements} moves / {hub.baseline_median_hourly.toFixed(0)} med
                    </dd>
                  </div>
                  <div className="rounded-xl bg-[#f5f5f7] p-3 tabular-nums">
                    <dt className="text-xs text-[#515154]">1h Inbound Delayed</dt>
                    <dd className="text-lg font-semibold text-[#1d1d1f] mt-0.5">
                      {Math.round(hub.inbound_delay_rate_1h * 100)}%
                    </dd>
                    <dd className="text-[11px] text-[#515154]">
                      {hub.delayed_inbound_count_1h} of {hub.total_inbound_count_1h} (&gt;15m)
                    </dd>
                  </div>
                  <div className="rounded-xl bg-[#f5f5f7] p-3 tabular-nums">
                    <dt className="text-xs text-[#515154]">Snapshot UTC</dt>
                    <dd className="text-lg font-semibold text-[#1d1d1f] mt-0.5">
                      {formatUtcHm(hub.reference_clock_utc).replace(' UTC', '')}
                    </dd>
                    <dd className="text-[11px] text-[#515154]">UTC Zulu</dd>
                  </div>
                </dl>

                {/* Hourly Bank Congestion Sparkbars */}
                <div className="space-y-1.5">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-[#515154]">
                    Hourly Schedule Bank Profile (05:00–22:00 UTC)
                  </h3>
                  <div
                    className="h-20 flex items-end gap-1 pt-2 px-2 rounded-xl bg-[#f5f5f7]"
                    role="img"
                    aria-label={`Hourly congestion profile at ${hub.iata}`}
                  >
                    {hub.hourly_profile.map((pt) => {
                      const heightPct = Math.max(8, Math.min(100, (pt.congestion_ratio / 2.2) * 100));
                      const colStyle = { '--col-height': `${heightPct.toFixed(1)}%` } as React.CSSProperties;
                      const isPeak = pt.congestion_ratio >= 1.25;
                      return (
                        <div key={pt.hour_utc} className="flex-1 h-full flex flex-col justify-end items-center gap-1">
                          <div
                            style={colStyle}
                            className={`congestion-col-fill w-full rounded-t-sm transition-all ${
                              isPeak ? 'bg-[#0071e3]' : 'bg-neutral-400/70'
                            }`}
                          />
                          <span className="text-[9px] text-[#515154] tabular-nums">
                            {pt.hour_utc % 3 === 0 ? String(pt.hour_utc).padStart(2, '0') : ''}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* High-Risk Departures Table */}
                <div className="space-y-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-[#515154]">
                    Highest-Risk Hub Departures (Select to Load Tail Chain)
                  </h3>
                  <div className="max-h-48 overflow-y-auto divide-y divide-black/[0.05] border border-black/[0.06] rounded-xl">
                    {hub.departures.slice(0, 8).map((dep) => {
                      const meta = riskBadgeMeta(dep.risk_tier);
                      return (
                        <button
                          key={`${dep.flight_id}-${dep.sched_dep_utc}`}
                          type="button"
                          onClick={() => setActiveTail(dep.tail_num)}
                          className="w-full px-3.5 py-2.5 text-left hover:bg-[#f5f5f7] transition flex items-center justify-between gap-2 cursor-pointer text-xs tabular-nums"
                        >
                          <div className="flex items-center gap-2">
                            <span className="font-semibold text-[#1d1d1f]">{dep.flight_id}</span>
                            <span className="text-[#515154]">→ {dep.dest}</span>
                            <span className="px-1.5 py-0.5 rounded bg-neutral-100 text-[#515154]">
                              {dep.tail_num} (Leg {dep.leg_number})
                            </span>
                          </div>
                          <div className="flex items-center gap-2.5">
                            <span className="text-[#515154]">
                              P(&gt;15m) <strong className="text-[#1d1d1f]">{Math.round(dep.prob_delay_15 * 100)}%</strong>
                            </span>
                            <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${meta.className}`}>
                              p50 {formatSignedMin(dep.p50_delay_min)}
                            </span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </>
            ) : (
              <p className="text-sm text-[#515154]">Loading hub congestion…</p>
            )}
          </article>
        </div>

        {/* Native Disclosure: Model Calibration, Feature Importance & Zero-Shot Hub Transfer */}
        {catalog && (
          <section aria-label="Model validation and ablation metrics">
            <details className="bg-white rounded-2xl border border-black/[0.07] shadow-2xs p-5">
              <summary className="font-semibold text-sm text-[#1d1d1f] cursor-pointer select-none flex items-center gap-2">
                <Layers className="w-4 h-4 text-[#0071e3]" aria-hidden="true" />
                Model Validation, Conformal Calibration &amp; Zero-Shot Global Hub Transferability
              </summary>

              <div className="mt-4 pt-4 border-t border-black/[0.06] grid grid-cols-1 md:grid-cols-3 gap-6 text-xs">
                <div className="space-y-2 tabular-nums">
                  <h3 className="font-semibold text-[#1d1d1f] flex items-center gap-1.5">
                    <Activity className="w-3.5 h-3.5 text-[#0071e3]" aria-hidden="true" />
                    Conformal CQR &amp; Out-of-Time Test
                  </h3>
                  <p className="text-[#515154]">
                    Trained on {catalog.model_card.test_metrics.n_train.toLocaleString()} US BTS legs, calibrated on{' '}
                    {catalog.model_card.test_metrics.n_calibration.toLocaleString()}, tested on{' '}
                    {catalog.model_card.test_metrics.n_test.toLocaleString()}.
                  </p>
                  <ul className="space-y-1 text-[#1d1d1f]">
                    <li>AUC (&gt;15 min arrival delay): <strong>{catalog.model_card.test_metrics.auc_delay_15}</strong></li>
                    <li>AUC (&gt;45 min severe delay): <strong>{catalog.model_card.test_metrics.auc_delay_45}</strong></li>
                    <li>
                      80% Interval Empirical Coverage:{' '}
                      <strong>{(catalog.model_card.conformal_cqr.calibrated_test_coverage_80 * 100).toFixed(1)}%</strong>{' '}
                      (q̂ = +{catalog.model_card.conformal_cqr.q_hat_80_min}m)
                    </li>
                    <li>Median p50 MAE: <strong>{catalog.model_card.test_metrics.mae_p50_min} min</strong></li>
                  </ul>
                </div>

                <div className="space-y-2 tabular-nums">
                  <h3 className="font-semibold text-[#1d1d1f]">Feature-Group Ablation Study</h3>
                  <ul className="space-y-1.5 text-[#515154]">
                    <li>
                      1. Schedule Only: AUC₁₅{' '}
                      <strong className="text-[#1d1d1f]">
                        {catalog.model_card.ablations['1_schedule_only']?.auc_delay_15}
                      </strong>{' '}
                      · AUC₄₅{' '}
                      <strong className="text-[#1d1d1f]">
                        {catalog.model_card.ablations['1_schedule_only']?.auc_delay_45}
                      </strong>
                    </li>
                    <li>
                      2. + Rotation &amp; Slack: AUC₁₅{' '}
                      <strong className="text-[#1d1d1f]">
                        {catalog.model_card.ablations['2_schedule_plus_rotation_slack']?.auc_delay_15}
                      </strong>{' '}
                      · AUC₄₅{' '}
                      <strong className="text-[#1d1d1f]">
                        {catalog.model_card.ablations['2_schedule_plus_rotation_slack']?.auc_delay_45}
                      </strong>
                    </li>
                    <li>
                      3. + Hub Congestion (Full): AUC₁₅{' '}
                      <strong className="text-[#1d1d1f]">{catalog.model_card.test_metrics.auc_delay_15}</strong> · AUC₄₅{' '}
                      <strong className="text-[#1d1d1f]">{catalog.model_card.test_metrics.auc_delay_45}</strong>
                    </li>
                    <li className="pt-1 text-emerald-800 font-medium">
                      Zero-Shot Unseen Hubs ({catalog.model_card.zero_shot_hub_transfer.held_out_hubs.join(', ')} held
                      out): AUC₄₅ = {catalog.model_card.zero_shot_hub_transfer.metrics.auc_delay_45}
                    </li>
                  </ul>
                </div>

                <div className="space-y-2 tabular-nums">
                  <h3 className="font-semibold text-[#1d1d1f]">Top LightGBM Gain Shares</h3>
                  <ul className="space-y-1.5">
                    {Object.entries(catalog.model_card.feature_importance)
                      .sort((a, b) => b[1] - a[1])
                      .slice(0, 5)
                      .map(([fname, share]) => {
                        const impStyle = {
                          '--imp-width': `${Math.min(100, share * 280).toFixed(1)}%`,
                        } as React.CSSProperties;
                        return (
                          <li key={fname} className="space-y-0.5">
                            <div className="flex justify-between text-[11px]">
                              <span className="text-[#515154]">{fname}</span>
                              <span className="font-semibold text-[#1d1d1f]">{(share * 100).toFixed(1)}%</span>
                            </div>
                            <div className="h-1.5 rounded-full bg-neutral-100 overflow-hidden">
                              <div style={impStyle} className="importance-bar-fill h-full rounded-full bg-[#0071e3]" />
                            </div>
                          </li>
                        );
                      })}
                  </ul>
                </div>
              </div>
            </details>
          </section>
        )}
      </main>

      <footer className="max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-5 text-xs text-[#515154] flex flex-wrap items-center justify-between gap-2 border-t border-black/[0.06]">
        <span>TailGraph · Stateless LightGBM + In-Memory Rotation Graph</span>
        <span>Zero External Databases · Ready for Vercel Serverless (&lt;250 MB)</span>
      </footer>
    </div>
  );
}
