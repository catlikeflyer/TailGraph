import React, { useEffect, useId, useRef, useState } from 'react';
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  FastForward,
  Gauge,
  Globe,
  Layers,
  Plane,
  Radio,
  Rewind,
  RotateCcw,
  Search,
  ShieldCheck,
  Terminal,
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
  effective_slack_min: 'Effective Slack (ETD − Prev ETA)',
  leg_number_of_day: 'Rotation Leg # of Day',
  origin_inbound_delay_rate_1h: 'Origin 1h Inbound Delay Rate',
  origin_congestion_ratio: 'Origin Congestion Ratio (vs med)',
  dest_congestion_ratio: 'Dest Congestion Ratio (vs med)',
  sched_block_min: 'Scheduled Block Duration (min)',
  hour_of_day: 'Departure Hour (UTC)',
  day_of_week: 'Day of Week (ISO 1–7)',
};

function formatZuluHm(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${String(d.getUTCHours()).padStart(2, '0')}:${String(d.getUTCMinutes()).padStart(2, '0')}Z`;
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

function riskBadgeMeta(tier: RiskTier): {
  label: string;
  shortLabel: string;
  badgeClass: string;
  stripBorder: string;
  barColor: string;
  textColor: string;
} {
  switch (tier) {
    case 'severe':
      return {
        label: 'SEVERE CASCADE',
        shortLabel: 'SEVERE',
        badgeClass: 'bg-rose-500/15 text-rose-300 border-rose-400/50',
        stripBorder: 'border-l-rose-500',
        barColor: 'bg-rose-500/35 border-rose-400',
        textColor: 'text-rose-300',
      };
    case 'high':
      return {
        label: 'HIGH RISK',
        shortLabel: 'HIGH',
        badgeClass: 'bg-amber-500/15 text-amber-300 border-amber-400/50',
        stripBorder: 'border-l-amber-400',
        barColor: 'bg-amber-500/35 border-amber-400',
        textColor: 'text-amber-300',
      };
    case 'moderate':
      return {
        label: 'ELEVATED',
        shortLabel: 'ELEV',
        badgeClass: 'bg-sky-500/15 text-sky-300 border-sky-400/50',
        stripBorder: 'border-l-sky-400',
        barColor: 'bg-sky-500/35 border-sky-400',
        textColor: 'text-sky-300',
      };
    default:
      return {
        label: 'NOMINAL',
        shortLabel: 'NOM',
        badgeClass: 'bg-emerald-500/15 text-emerald-300 border-emerald-400/50',
        stripBorder: 'border-l-emerald-400',
        barColor: 'bg-emerald-500/35 border-emerald-400',
        textColor: 'text-emerald-300',
      };
  }
}

function slackBadgeMeta(status: SlackStatus): {
  label: string;
  badgeClass: string;
  containerClass: string;
} {
  if (status === 'deficit') {
    return {
      label: 'DEFICIT',
      badgeClass: 'bg-rose-500/20 text-rose-300 border-rose-400/50',
      containerClass: 'hazard-stripe-deficit border-rose-500/40',
    };
  }
  if (status === 'tight') {
    return {
      label: 'TIGHT',
      badgeClass: 'bg-amber-500/20 text-amber-300 border-amber-400/50',
      containerClass: 'hazard-stripe-tight border-amber-500/40',
    };
  }
  return {
    label: 'NOMINAL',
    badgeClass: 'bg-emerald-500/15 text-emerald-300 border-emerald-400/45',
    containerClass: 'bg-[#090e15] border-[#1f2d40]',
  };
}

function statusDisplayLabel(status: LegRiskScore['status']): string {
  if (status === 'en_route') return 'AIRBORNE';
  if (status === 'landed') return 'LANDED';
  return 'SCHEDULED';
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
      setSearchError('Enter a tail registration (XA-AMX, N841TG), flight ID (AM680), or hub IATA (MEX, ICN, LHR).');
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
        `NO MATCH FOR "${raw}" — TRY XA-AMX, HL7644, G-XWBA, N841TG, AM680, MEX, ICN, OR LHR.`,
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
      setStatusAnnouncement(`Simulation clock updated to ${formatZuluHm(resp.reference_clock_utc)}`);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Unable to advance replay clock.');
    } finally {
      setStepping(false);
    }
  }

  const selectedLeg: LegRiskScore | null = chain?.legs[selectedLegIdx] ?? chain?.legs[0] ?? null;
  const activeZulu = chain?.reference_clock_utc ?? catalog?.reference_clock_utc;

  return (
    <div className="occ-canvas min-h-screen flex flex-col text-[#e6edf6]">
      {/* Live polite status region for screen readers */}
      <div role="status" aria-live="polite" className="sr-only">
        {statusAnnouncement}
      </div>

      {/* Avionics Top Annunciator Bar */}
      <header className="sticky top-0 z-20 bg-[#080d14]/95 backdrop-blur-md border-b border-[#1f2d40]">
        <div className="max-w-[1400px] mx-auto px-4 sm:px-6 py-2.5 flex flex-wrap items-center justify-between gap-3">
          {/* Brand & System Designation */}
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-sm bg-[#0f1926] border border-sky-400/40 flex items-center justify-center relative">
              <svg
                viewBox="0 0 24 24"
                className="w-5 h-5 text-sky-400"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="9" strokeOpacity="0.35" strokeDasharray="3 2" />
                <path d="M12 3v3M12 18v3M3 12h3M18 12h3" strokeOpacity="0.45" />
                <path d="M12 6.5l1.6 4.2 3.9 1.3-3.9 1.1-1.6 4.4-1.6-4.4-3.9-1.1 3.9-1.3L12 6.5z" fill="currentColor" fillOpacity="0.22" />
              </svg>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-mono-tech text-base font-bold tracking-[0.14em] uppercase text-[#e6edf6] leading-none">
                  TAILGRAPH
                </h1>
                <span className="font-mono-tech text-[10px] font-semibold tracking-[0.12em] uppercase px-1.5 py-0.5 rounded-xs bg-sky-500/15 text-sky-300 border border-sky-400/35">
                  OCC // ROTATION RISK
                </span>
              </div>
              <p className="text-[11px] text-[#94a3b8] mt-0.5 tracking-wide">
                US BTS Scale-Invariant Model · Global Zero-Shot Tail Propagation
              </p>
            </div>
          </div>

          {/* Right Avionics Telemetry: Zulu Chronometer + Datalink + Live Switch */}
          <div className="flex flex-wrap items-center gap-2.5">
            {activeZulu && (
              <div
                className="mfd-inset px-2.5 py-1 rounded-xs flex items-center gap-2"
                aria-label={`Reference Zulu time ${formatZuluHm(activeZulu)}`}
              >
                <span className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-[#94a3b8]">
                  ZULU
                </span>
                <span className="font-mono-tech text-sm font-semibold text-amber-300 tracking-wider">
                  {formatZuluHm(activeZulu)}
                </span>
              </div>
            )}

            <div className="mfd-inset px-2.5 py-1 rounded-xs inline-flex items-center gap-1.5 font-mono-tech text-[11px] text-[#cbd5e1]">
              {mode === 'live' ? (
                <Radio className="w-3.5 h-3.5 text-emerald-400 shrink-0" aria-hidden="true" />
              ) : (
                <Clock className="w-3.5 h-3.5 text-sky-400 shrink-0" aria-hidden="true" />
              )}
              <span className="uppercase tracking-wider">
                {chain?.provider_label ?? 'SYNCING DATALINK…'}
              </span>
            </div>

            <div className="flex items-center gap-2.5 px-3 py-1 rounded-xs bg-[#111926] border border-[#3b516e]">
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
              <label
                htmlFor={modeSwitchId}
                className="font-mono-tech text-xs font-medium uppercase tracking-wider text-[#e6edf6] cursor-pointer select-none"
              >
                LIVE ADS-B
              </label>
            </div>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1400px] w-full mx-auto px-4 sm:px-6 py-4 space-y-4">
        {/* FMC / Dispatch Command Strip */}
        <section
          aria-label="Dispatch lookup and fleet presets"
          className="mfd-panel rounded-sm p-4 space-y-3.5"
        >
          <search>
            <form action="/search" method="GET" onSubmit={handleSearchSubmit} noValidate className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor={searchInputId}
                  className="font-mono-tech text-[11px] font-semibold uppercase tracking-[0.14em] text-[#94a3b8] inline-flex items-center gap-1.5"
                >
                  <Terminal className="w-3.5 h-3.5 text-sky-400" aria-hidden="true" />
                  DISPATCH QUERY // TAIL REG · FLIGHT ID · HUB IATA
                </label>
                <span className="hidden sm:inline font-mono-tech text-[10px] uppercase tracking-widest text-[#7c8ea6]">
                  ZERO CARRIER / AIRPORT ID LEAKAGE
                </span>
              </div>

              <div className="flex flex-col sm:flex-row gap-2">
                <div className="relative flex-1">
                  <Search
                    className="w-4 h-4 text-sky-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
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
                    placeholder="XA-AMX, HL7644, G-XWBA, N841TG, AM680, MEX, ICN, LHR"
                    className="search-field-input w-full pl-10 pr-4 rounded-xs bg-[#070b10] border border-[#3b516e] focus:border-sky-400 text-[#e6edf6] placeholder:text-[#64748b] uppercase tracking-wider transition"
                  />
                </div>
                <button
                  type="submit"
                  disabled={loading}
                  className="tap-target px-6 rounded-xs bg-sky-500 hover:bg-sky-400 text-[#04111d] font-mono-tech font-bold uppercase tracking-[0.12em] text-xs transition cursor-pointer disabled:opacity-60 border border-sky-300/60"
                >
                  {loading ? 'SYNCING…' : 'EXEC INSPECT'}
                </button>
              </div>

              <p
                id={searchHelpId}
                className={`font-mono-tech text-[11px] flex items-center gap-1.5 ${
                  searchError ? 'text-rose-300 font-medium' : 'text-[#94a3b8]'
                }`}
              >
                {searchError && <AlertOctagon className="w-3.5 h-3.5 shrink-0 text-rose-400" aria-hidden="true" />}
                <span>
                  {searchError ??
                    'Scale-invariant US BTS turnaround & congestion ratios — generalizes zero-shot to any global hub.'}
                </span>
              </p>
            </form>
          </search>

          {/* Active Fleet Presets & Sector Hubs */}
          <div className="pt-3 border-t border-[#1a2636] flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] text-[#94a3b8] mr-1">
                FLEET:
              </span>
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
                    className={`font-mono-tech px-2.5 py-1.5 rounded-xs text-xs font-medium transition cursor-pointer border ${
                      isSelected
                        ? 'bg-sky-500/20 text-sky-200 border-sky-400 border-b-2 border-b-sky-300'
                        : 'bg-[#090e15] text-[#cbd5e1] border-[#26364d] hover:border-[#4c678a] hover:bg-[#111926]'
                    }`}
                  >
                    {ft.tail_num}
                    <span className="text-[#7c8ea6] ml-1.5">{ft.primary_hub}</span>
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] text-[#94a3b8] mr-1 inline-flex items-center gap-1">
                <Globe className="w-3.5 h-3.5 text-sky-400" aria-hidden="true" />
                SECTORS:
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
                    className={`font-mono-tech px-2.5 py-1 rounded-xs text-xs font-semibold tracking-wider transition cursor-pointer border ${
                      isHub
                        ? 'bg-amber-500/20 text-amber-200 border-amber-400'
                        : 'bg-[#090e15] text-[#94a3b8] border-[#26364d] hover:text-[#e6edf6] hover:border-[#4c678a]'
                    }`}
                  >
                    {iata}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Replay Chronometer Control Strip */}
        {mode === 'replay' && chain && (
          <section
            aria-label="Disruption day replay clock"
            className="mfd-panel rounded-sm px-4 py-2.5 flex flex-wrap items-center justify-between gap-3"
          >
            <div className="flex flex-wrap items-center gap-4">
              <div className="flex items-center gap-2.5">
                <span className="font-mono-tech text-[10px] uppercase tracking-[0.14em] font-semibold text-sky-300 px-1.5 py-0.5 rounded-xs bg-sky-500/15 border border-sky-400/35">
                  SIM CHRONO
                </span>
                <span className="font-mono-tech text-base font-bold text-amber-300 tracking-wider">
                  {formatZuluHm(chain.reference_clock_utc)}
                </span>
              </div>
              {fleetCounts && (
                <div className="flex items-center gap-3 font-mono-tech text-xs text-[#94a3b8] border-l border-[#1f2d40] pl-4">
                  <span>
                    LND <strong className="text-emerald-300">{fleetCounts.landed}</strong>
                  </span>
                  <span>
                    AIR <strong className="text-sky-300">{fleetCounts.enRoute}</strong>
                  </span>
                  <span>
                    SKD <strong className="text-[#e6edf6]">{fleetCounts.scheduled}</strong>
                  </span>
                </div>
              )}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={stepping}
                onClick={() => handleStepClock(-90, false)}
                className="font-mono-tech inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xs text-xs font-medium bg-[#111926] hover:bg-[#192538] text-[#e6edf6] border border-[#3b516e] transition cursor-pointer disabled:opacity-50"
              >
                <Rewind className="w-3.5 h-3.5 text-sky-400" aria-hidden="true" />
                −90M
              </button>
              <button
                type="button"
                disabled={stepping}
                onClick={() => handleStepClock(90, false)}
                className="font-mono-tech inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xs text-xs font-bold bg-amber-400 hover:bg-amber-300 text-[#090d14] border border-amber-300 transition cursor-pointer disabled:opacity-50"
              >
                <FastForward className="w-3.5 h-3.5" aria-hidden="true" />
                STEP +90M
              </button>
              <button
                type="button"
                disabled={stepping}
                onClick={() => handleStepClock(0, true)}
                className="font-mono-tech inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xs text-xs font-medium bg-[#090e15] border border-[#2d4059] hover:border-[#4c678a] text-[#cbd5e1] transition cursor-pointer disabled:opacity-50"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                RST
              </button>
            </div>
          </section>
        )}

        {/* Aircraft Rotation Flight Progress Strips */}
        {chain && (
          <section aria-labelledby="rotation-heading" className="mfd-panel rounded-sm p-4 sm:p-5 space-y-4">
            {/* Tail Header & Summary Instruments */}
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-3.5 border-b border-[#1a2636]">
              <div>
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-[#94a3b8]">
                    TAIL REG
                  </span>
                  <h2
                    id="rotation-heading"
                    className="font-mono-tech text-2xl font-bold tracking-wider text-[#e6edf6]"
                  >
                    {chain.tail_num}
                  </h2>
                  <span className="font-mono-tech px-2 py-0.5 rounded-xs text-xs font-medium bg-[#121c2a] text-[#cbd5e1] border border-[#2a3b52]">
                    {chain.carrier} · {chain.aircraft_type}
                  </span>
                  <span className="font-mono-tech px-2 py-0.5 rounded-xs text-xs font-semibold bg-sky-500/15 text-sky-300 border border-sky-400/35">
                    {chain.total_legs} SECTORS
                  </span>
                </div>
                <p className="text-xs sm:text-sm text-[#94a3b8] mt-1">{chain.headline}</p>
              </div>

              <dl className="grid grid-cols-3 gap-2.5 sm:gap-3 font-mono-tech">
                <div className="mfd-inset px-3 py-2 rounded-xs min-w-[104px]">
                  <dt className="text-[10px] uppercase tracking-[0.12em] text-[#94a3b8]">PEAK P(&gt;15M)</dt>
                  <dd
                    className={`text-lg font-bold mt-0.5 ${
                      chain.max_prob_delay_15 >= 0.65
                        ? 'text-rose-300'
                        : chain.max_prob_delay_15 >= 0.4
                          ? 'text-amber-300'
                          : 'text-emerald-300'
                    }`}
                  >
                    {Math.round(chain.max_prob_delay_15 * 100)}%
                  </dd>
                </div>
                <div className="mfd-inset px-3 py-2 rounded-xs min-w-[104px]">
                  <dt className="text-[10px] uppercase tracking-[0.12em] text-[#94a3b8]">PEAK P(&gt;45M)</dt>
                  <dd
                    className={`text-lg font-bold mt-0.5 ${
                      chain.max_prob_delay_45 >= 0.35
                        ? 'text-rose-300'
                        : chain.max_prob_delay_45 >= 0.2
                          ? 'text-amber-300'
                          : 'text-sky-300'
                    }`}
                  >
                    {Math.round(chain.max_prob_delay_45 * 100)}%
                  </dd>
                </div>
                <div className="mfd-inset px-3 py-2 rounded-xs min-w-[104px]">
                  <dt className="text-[10px] uppercase tracking-[0.12em] text-[#94a3b8]">ABSORBED</dt>
                  <dd className="text-lg font-bold text-emerald-300 mt-0.5">
                    {Math.round(chain.total_slack_absorbed_min)}m
                  </dd>
                </div>
              </dl>
            </div>

            {/* Horizontal ATC Flight Progress Strip Chain */}
            <div className="overflow-x-auto pb-2">
              <ol className="flex items-stretch gap-2.5 min-w-max">
                {chain.legs.map((leg, idx) => {
                  const isSelected = idx === selectedLegIdx;
                  const riskMeta = riskBadgeMeta(leg.risk_tier);
                  const slackMeta = slackBadgeMeta(leg.slack_status);
                  const barVars = computeIntervalVars(leg.p10_delay_min, leg.p50_delay_min, leg.p90_delay_min);

                  return (
                    <li key={leg.flight_id} className="flex items-stretch gap-2.5">
                      {/* Ground Turnaround Connector */}
                      {idx > 0 && (
                        <div
                          className={`w-36 shrink-0 rounded-xs border p-2.5 flex flex-col justify-center items-center text-center space-y-1.5 ${slackMeta.containerClass}`}
                          aria-label={`Turnaround before Leg ${leg.leg_number}`}
                        >
                          <span className="font-mono-tech text-[9px] uppercase tracking-[0.16em] text-[#94a3b8]">
                            GROUND TURN
                          </span>
                          <span
                            className={`font-mono-tech inline-flex items-center gap-1 px-1.5 py-0.5 rounded-xs text-[10px] font-bold tracking-wider border ${slackMeta.badgeClass}`}
                          >
                            {leg.slack_status === 'deficit' ? (
                              <AlertOctagon className="w-3 h-3" aria-hidden="true" />
                            ) : leg.slack_status === 'tight' ? (
                              <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                            ) : (
                              <CheckCircle2 className="w-3 h-3" aria-hidden="true" />
                            )}
                            {slackMeta.label}
                          </span>
                          <div className="font-mono-tech text-xs font-bold text-[#e6edf6]">
                            {Math.round(leg.effective_slack_min)}m EFF
                          </div>
                          <div className="font-mono-tech text-[10px] text-[#94a3b8] leading-tight">
                            {Math.round(leg.turnaround_slack_min)}m SKD · {Math.round(leg.absorbed_delay_min)}m ABS
                          </div>
                          <ArrowRight className="w-3.5 h-3.5 text-sky-400/70" aria-hidden="true" />
                        </div>
                      )}

                      {/* ATC Flight Progress Strip Card */}
                      <button
                        type="button"
                        onClick={() => handleSelectLeg(idx, leg)}
                        aria-pressed={isSelected}
                        className={`w-[300px] text-left rounded-xs p-3.5 transition cursor-pointer border border-l-4 flex flex-col justify-between space-y-3 ${riskMeta.stripBorder} ${
                          isSelected
                            ? 'bg-[#131e2e] border-sky-400 ring-1 ring-sky-400/40'
                            : 'bg-[#0b111a] border-[#223044] hover:bg-[#101825] hover:border-[#3b516e]'
                        }`}
                      >
                        {/* Top Strip Header */}
                        <div className="space-y-2.5">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono-tech text-xs font-bold tracking-wider text-sky-300">
                              L{String(leg.leg_number).padStart(2, '0')} · {leg.flight_id}
                            </span>
                            <span
                              className={`font-mono-tech inline-flex items-center gap-1 px-1.5 py-0.5 rounded-xs text-[10px] font-bold tracking-wider border ${
                                leg.status === 'landed'
                                  ? 'bg-[#162030] text-[#cbd5e1] border-[#334763]'
                                  : riskMeta.badgeClass
                              }`}
                            >
                              {leg.status !== 'landed' && leg.risk_tier === 'severe' && (
                                <AlertOctagon className="w-3 h-3" aria-hidden="true" />
                              )}
                              {leg.status !== 'landed' && leg.risk_tier === 'high' && (
                                <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                              )}
                              {leg.status === 'landed' ? 'LANDED' : riskMeta.label}
                            </span>
                          </div>

                          {/* Route Vector */}
                          <div className="flex items-center justify-between gap-2 py-1 border-y border-[#1a2636]">
                            <div className="flex items-center gap-2 font-mono-tech">
                              <span className="text-xl font-bold tracking-wider text-[#e6edf6]">
                                {leg.origin}
                              </span>
                              <div className="flex items-center gap-1 text-sky-400/80" aria-hidden="true">
                                <span className="w-4 h-px bg-sky-400/50" />
                                <Plane className="w-3.5 h-3.5 rotate-45" />
                                <span className="w-4 h-px bg-sky-400/50" />
                              </div>
                              <span className="text-xl font-bold tracking-wider text-[#e6edf6]">
                                {leg.dest}
                              </span>
                            </div>
                            <span className="font-mono-tech text-[10px] font-semibold tracking-[0.12em] uppercase text-[#94a3b8]">
                              {statusDisplayLabel(leg.status)}
                            </span>
                          </div>

                          {/* Zulu Times */}
                          <div className="font-mono-tech text-[11px] text-[#94a3b8] flex justify-between">
                            <span>ETD <strong className="text-[#e6edf6]">{formatZuluHm(leg.sched_dep_utc)}</strong></span>
                            <span>ETA <strong className="text-[#e6edf6]">{formatZuluHm(leg.sched_arr_utc)}</strong></span>
                          </div>
                        </div>

                        {/* Calibrated Conformal Delay Instrument Tape */}
                        <div className="space-y-1.5 pt-2 border-t border-[#1a2636]" style={barVars}>
                          <div className="flex items-center justify-between font-mono-tech text-[11px]">
                            <span className="text-[#94a3b8]">
                              P50{' '}
                              <strong className={`font-bold ${riskMeta.textColor}`}>
                                {formatSignedMin(leg.p50_delay_min)}
                              </strong>
                            </span>
                            <span className="text-[#94a3b8]">
                              CQR80 [{formatSignedMin(leg.p10_delay_min)}, {formatSignedMin(leg.p90_delay_min)}]
                            </span>
                          </div>

                          <div
                            className="delay-tape-bg relative h-4 rounded-xs border border-[#243449] overflow-hidden"
                            role="img"
                            aria-label={`Predicted delay median ${formatSignedMin(leg.p50_delay_min)}, calibrated range ${formatSignedMin(leg.p10_delay_min)} to ${formatSignedMin(leg.p90_delay_min)}`}
                          >
                            {/* 0m on-time hairline */}
                            <div className="cqr-zero-line absolute top-0 bottom-0 w-px bg-slate-400/70" />
                            {/* +15m DOT threshold hairline */}
                            <div className="cqr-dot15-line absolute top-0 bottom-0 w-px bg-amber-400/80" />
                            {/* Calibrated [p10, p90] span */}
                            <div
                              className={`cqr-range-fill absolute top-0.5 bottom-0.5 rounded-[1px] border ${riskMeta.barColor}`}
                            />
                            {/* Median p50 bug */}
                            <div className="cqr-median-pin absolute top-0 bottom-0 w-1 -ml-0.5 bg-[#e6edf6]" />
                          </div>

                          <div className="flex items-center justify-between font-mono-tech text-[10px] text-[#94a3b8]">
                            <span>P(&gt;15M) <strong className="text-[#e6edf6]">{Math.round(leg.prob_delay_15 * 100)}%</strong></span>
                            <span>P(&gt;45M) <strong className="text-[#e6edf6]">{Math.round(leg.prob_delay_45 * 100)}%</strong></span>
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

        {/* Lower MFD Dual-Bay: Leg Telemetry Inspector + Hub Traffic Scope */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Left MFD: Selected Leg Feature Vector & Blast Radius */}
          <article
            aria-labelledby="leg-inspector-heading"
            className="lg:col-span-6 mfd-panel rounded-sm p-4 sm:p-5 space-y-4"
          >
            <div className="flex items-start justify-between gap-3 pb-3 border-b border-[#1a2636]">
              <div>
                <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-sky-400">
                  MFD-1 // LEG TELEMETRY &amp; FEATURE VECTOR
                </div>
                <h2
                  id="leg-inspector-heading"
                  className="font-mono-tech text-sm sm:text-base font-bold text-[#e6edf6] mt-0.5"
                >
                  {selectedLeg
                    ? `L${String(selectedLeg.leg_number).padStart(2, '0')} · ${selectedLeg.flight_id} (${selectedLeg.origin} → ${selectedLeg.dest})`
                    : 'LEG FEATURE INSPECTOR'}
                </h2>
                <p className="text-xs text-[#94a3b8] mt-0.5">
                  10 scale-invariant inputs scored by native LightGBM{' '}
                  <code className="font-mono-tech text-sky-300">model.txt</code>
                </p>
              </div>
              <span className="font-mono-tech inline-flex items-center gap-1 px-2 py-1 rounded-xs text-[10px] font-semibold uppercase tracking-wider bg-emerald-500/15 text-emerald-300 border border-emerald-400/40 shrink-0">
                <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
                NO ID LEAK
              </span>
            </div>

            {selectedLeg && (
              <>
                <dl className="mfd-inset rounded-xs divide-y divide-[#162233] text-xs">
                  {Object.entries(selectedLeg.features).map(([key, val]) => (
                    <div
                      key={key}
                      className="px-3 py-2 flex items-center justify-between gap-4 hover:bg-[#0f1724] transition"
                    >
                      <dt className="text-[#94a3b8]">{FEATURE_LABELS[key] ?? key}</dt>
                      <dd className="font-mono-tech font-semibold text-[#e6edf6]">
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
                  <div className="rounded-xs bg-[#101927] border border-sky-400/35 border-l-4 border-l-sky-400 p-3 text-xs space-y-1">
                    <div className="font-mono-tech text-[11px] font-bold uppercase tracking-wider text-sky-300">
                      ACARS ADVISORY // BLAST RADIUS ({flightInspector.flight_id})
                    </div>
                    <p className="text-[#cbd5e1] leading-relaxed">
                      Upstream prior sectors:{' '}
                      <strong className="font-mono-tech text-[#e6edf6]">
                        {flightInspector.upstream_legs.length}
                      </strong>{' '}
                      · Downstream dependent sectors at risk:{' '}
                      <strong className="font-mono-tech text-amber-300">
                        {flightInspector.downstream_legs.length}
                      </strong>
                      {flightInspector.downstream_legs.length > 0 && (
                        <span className="font-mono-tech text-[#94a3b8]">
                          {' '}
                          [{flightInspector.downstream_legs.map((d) => `${d.flight_id}→${d.dest}`).join(', ')}]
                        </span>
                      )}
                    </p>
                  </div>
                )}
              </>
            )}
          </article>

          {/* Right MFD: Hub Congestion & 1-Hour Arrival Bank Scope */}
          <article
            aria-labelledby="hub-monitor-heading"
            className="lg:col-span-6 mfd-panel rounded-sm p-4 sm:p-5 space-y-4"
          >
            {hub ? (
              <>
                <div className="flex items-start justify-between gap-3 pb-3 border-b border-[#1a2636]">
                  <div>
                    <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-amber-400">
                      MFD-2 // SECTOR TRAFFIC &amp; ARRIVAL BANK
                    </div>
                    <h2
                      id="hub-monitor-heading"
                      className="font-mono-tech text-sm sm:text-base font-bold text-[#e6edf6] mt-0.5 flex items-center gap-2"
                    >
                      <Gauge className="w-4 h-4 text-amber-400" aria-hidden="true" />
                      HUB CONGESTION SCOPE · {hub.iata}
                    </h2>
                    <p className="text-xs text-[#94a3b8] mt-0.5">
                      Rolling 1-hour scheduled bank density &amp; inbound arrival delay cascade
                    </p>
                  </div>
                  <span className="font-mono-tech px-2 py-1 rounded-xs text-[11px] font-semibold bg-[#121c2a] text-sky-300 border border-[#2a3b52] shrink-0">
                    {hub.active_tails_count} TAILS
                  </span>
                </div>

                {/* 3 Recessed Hub Instruments */}
                <dl className="grid grid-cols-3 gap-2.5 font-mono-tech">
                  <div className="mfd-inset rounded-xs p-2.5">
                    <dt className="text-[10px] uppercase tracking-[0.1em] text-[#94a3b8]">CONGESTION</dt>
                    <dd
                      className={`text-lg font-bold mt-0.5 ${
                        hub.congestion_ratio >= 1.25 ? 'text-amber-300' : 'text-sky-300'
                      }`}
                    >
                      {hub.congestion_ratio.toFixed(2)}×
                    </dd>
                    <dd className="text-[10px] text-[#94a3b8]">
                      {hub.current_1h_movements} / {hub.baseline_median_hourly.toFixed(0)} MED
                    </dd>
                  </div>
                  <div className="mfd-inset rounded-xs p-2.5">
                    <dt className="text-[10px] uppercase tracking-[0.1em] text-[#94a3b8]">1H INB DELAY</dt>
                    <dd
                      className={`text-lg font-bold mt-0.5 ${
                        hub.inbound_delay_rate_1h >= 0.35 ? 'text-rose-300' : 'text-emerald-300'
                      }`}
                    >
                      {Math.round(hub.inbound_delay_rate_1h * 100)}%
                    </dd>
                    <dd className="text-[10px] text-[#94a3b8]">
                      {hub.delayed_inbound_count_1h} OF {hub.total_inbound_count_1h} (&gt;15M)
                    </dd>
                  </div>
                  <div className="mfd-inset rounded-xs p-2.5">
                    <dt className="text-[10px] uppercase tracking-[0.1em] text-[#94a3b8]">SNAPSHOT</dt>
                    <dd className="text-lg font-bold text-amber-300 mt-0.5">
                      {formatZuluHm(hub.reference_clock_utc)}
                    </dd>
                    <dd className="text-[10px] text-[#94a3b8]">UTC ZULU</dd>
                  </div>
                </dl>

                {/* Hourly Bank Congestion Scope */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <h3 className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] text-[#94a3b8]">
                      HOURLY BANK PROFILE (05Z–22Z)
                    </h3>
                    <span className="font-mono-tech text-[10px] text-[#7c8ea6]">
                      AMBER ≥ 1.25× SATURATION
                    </span>
                  </div>
                  <div
                    className="mfd-inset relative h-24 flex items-end gap-1 pt-3 pb-1 px-2 rounded-xs"
                    role="img"
                    aria-label={`Hourly congestion profile at ${hub.iata}`}
                  >
                    {/* 1.0x Baseline reference line */}
                    <div
                      className="absolute left-2 right-2 bottom-[48%] border-t border-dashed border-slate-500/45 pointer-events-none"
                      aria-hidden="true"
                    />
                    {hub.hourly_profile.map((pt) => {
                      const heightPct = Math.max(8, Math.min(100, (pt.congestion_ratio / 2.2) * 100));
                      const colStyle = { '--col-height': `${heightPct.toFixed(1)}%` } as React.CSSProperties;
                      const isPeak = pt.congestion_ratio >= 1.25;
                      return (
                        <div key={pt.hour_utc} className="flex-1 h-full flex flex-col justify-end items-center gap-1">
                          <div
                            style={colStyle}
                            className={`congestion-col-fill w-full rounded-t-[1px] transition-all ${
                              isPeak
                                ? 'bg-amber-400/85 border-t border-amber-200'
                                : 'bg-sky-500/55 border-t border-sky-300/60'
                            }`}
                          />
                          <span className="font-mono-tech text-[9px] text-[#94a3b8]">
                            {pt.hour_utc % 3 === 0 ? `${String(pt.hour_utc).padStart(2, '0')}Z` : ''}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* FIDS-Style High-Risk Departures Queue */}
                <div className="space-y-1.5">
                  <h3 className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] text-[#94a3b8]">
                    HIGH-RISK DEPARTURE QUEUE (SELECT TO LOAD TAIL)
                  </h3>
                  <div className="mfd-inset rounded-xs overflow-hidden">
                    <div className="grid grid-cols-12 px-3 py-1.5 bg-[#0d1520] border-b border-[#1f2d40] font-mono-tech text-[10px] uppercase tracking-wider text-[#7c8ea6]">
                      <span className="col-span-3">FLT</span>
                      <span className="col-span-2">DEST</span>
                      <span className="col-span-3">TAIL</span>
                      <span className="col-span-2 text-right">P&gt;15</span>
                      <span className="col-span-2 text-right">P50</span>
                    </div>
                    <div className="max-h-48 overflow-y-auto divide-y divide-[#162233]">
                      {hub.departures.slice(0, 8).map((dep) => {
                        const meta = riskBadgeMeta(dep.risk_tier);
                        return (
                          <button
                            key={`${dep.flight_id}-${dep.sched_dep_utc}`}
                            type="button"
                            onClick={() => setActiveTail(dep.tail_num)}
                            className="w-full grid grid-cols-12 items-center px-3 py-2 text-left hover:bg-[#131e2e] transition cursor-pointer font-mono-tech text-xs"
                          >
                            <span className="col-span-3 font-bold text-[#e6edf6]">{dep.flight_id}</span>
                            <span className="col-span-2 text-sky-300">{dep.dest}</span>
                            <span className="col-span-3 text-[#94a3b8] truncate">
                              {dep.tail_num} <span className="text-[10px]">L{dep.leg_number}</span>
                            </span>
                            <span className="col-span-2 text-right font-semibold text-[#e6edf6]">
                              {Math.round(dep.prob_delay_15 * 100)}%
                            </span>
                            <span className="col-span-2 text-right">
                              <span
                                className={`inline-block px-1.5 py-0.5 rounded-xs text-[10px] font-bold border ${meta.badgeClass}`}
                              >
                                {formatSignedMin(dep.p50_delay_min)}
                              </span>
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </>
            ) : (
              <p className="font-mono-tech text-xs text-[#94a3b8]">SYNCING HUB CONGESTION TELEMETRY…</p>
            )}
          </article>
        </div>

        {/* Native Disclosure: Model Validation, Conformal CQR & Ablation Spec */}
        {catalog && (
          <section aria-label="Model validation and ablation metrics">
            <details className="mfd-panel rounded-sm p-4">
              <summary className="font-mono-tech font-semibold text-xs uppercase tracking-[0.12em] text-[#e6edf6] cursor-pointer select-none flex items-center gap-2">
                <Layers className="w-4 h-4 text-sky-400" aria-hidden="true" />
                MODEL SPEC // CONFORMAL CQR CALIBRATION &amp; ZERO-SHOT HUB TRANSFERABILITY
              </summary>

              <div className="mt-4 pt-4 border-t border-[#1a2636] grid grid-cols-1 md:grid-cols-3 gap-5 text-xs">
                <div className="mfd-inset rounded-xs p-3.5 space-y-2 font-mono-tech">
                  <h3 className="font-bold text-sky-300 uppercase tracking-wider flex items-center gap-1.5">
                    <Activity className="w-3.5 h-3.5" aria-hidden="true" />
                    CONFORMAL CQR &amp; TEST
                  </h3>
                  <p className="text-[#94a3b8] font-sans">
                    Trained on {catalog.model_card.test_metrics.n_train.toLocaleString()} US BTS legs, calibrated on{' '}
                    {catalog.model_card.test_metrics.n_calibration.toLocaleString()}, tested on{' '}
                    {catalog.model_card.test_metrics.n_test.toLocaleString()}.
                  </p>
                  <ul className="space-y-1 text-[#cbd5e1]">
                    <li>
                      AUC (&gt;15m): <strong className="text-[#e6edf6]">{catalog.model_card.test_metrics.auc_delay_15}</strong>
                    </li>
                    <li>
                      AUC (&gt;45m): <strong className="text-[#e6edf6]">{catalog.model_card.test_metrics.auc_delay_45}</strong>
                    </li>
                    <li>
                      80% CQR Coverage:{' '}
                      <strong className="text-emerald-300">
                        {(catalog.model_card.conformal_cqr.calibrated_test_coverage_80 * 100).toFixed(1)}%
                      </strong>{' '}
                      (q̂ = +{catalog.model_card.conformal_cqr.q_hat_80_min}m)
                    </li>
                    <li>
                      Median p50 MAE:{' '}
                      <strong className="text-[#e6edf6]">{catalog.model_card.test_metrics.mae_p50_min}m</strong>
                    </li>
                  </ul>
                </div>

                <div className="mfd-inset rounded-xs p-3.5 space-y-2 font-mono-tech">
                  <h3 className="font-bold text-amber-300 uppercase tracking-wider">ABLATION STUDY</h3>
                  <ul className="space-y-1.5 text-[#94a3b8]">
                    <li>
                      1. Schedule Only: AUC₁₅{' '}
                      <strong className="text-[#e6edf6]">
                        {catalog.model_card.ablations['1_schedule_only']?.auc_delay_15}
                      </strong>{' '}
                      · AUC₄₅{' '}
                      <strong className="text-[#e6edf6]">
                        {catalog.model_card.ablations['1_schedule_only']?.auc_delay_45}
                      </strong>
                    </li>
                    <li>
                      2. + Rotation Slack: AUC₁₅{' '}
                      <strong className="text-[#e6edf6]">
                        {catalog.model_card.ablations['2_schedule_plus_rotation_slack']?.auc_delay_15}
                      </strong>{' '}
                      · AUC₄₅{' '}
                      <strong className="text-[#e6edf6]">
                        {catalog.model_card.ablations['2_schedule_plus_rotation_slack']?.auc_delay_45}
                      </strong>
                    </li>
                    <li>
                      3. + Hub Congestion: AUC₁₅{' '}
                      <strong className="text-sky-300">{catalog.model_card.test_metrics.auc_delay_15}</strong> · AUC₄₅{' '}
                      <strong className="text-sky-300">{catalog.model_card.test_metrics.auc_delay_45}</strong>
                    </li>
                    <li className="pt-1.5 border-t border-[#1a2636] text-emerald-300 font-semibold">
                      Zero-Shot Unseen Hubs ({catalog.model_card.zero_shot_hub_transfer.held_out_hubs.join(', ')}):
                      AUC₄₅ = {catalog.model_card.zero_shot_hub_transfer.metrics.auc_delay_45}
                    </li>
                  </ul>
                </div>

                <div className="mfd-inset rounded-xs p-3.5 space-y-2 font-mono-tech">
                  <h3 className="font-bold text-sky-300 uppercase tracking-wider">LIGHTGBM GAIN SHARES</h3>
                  <ul className="space-y-2">
                    {Object.entries(catalog.model_card.feature_importance)
                      .sort((a, b) => b[1] - a[1])
                      .slice(0, 5)
                      .map(([fname, share]) => {
                        const impStyle = {
                          '--imp-width': `${Math.min(100, share * 280).toFixed(1)}%`,
                        } as React.CSSProperties;
                        return (
                          <li key={fname} className="space-y-1">
                            <div className="flex justify-between text-[11px]">
                              <span className="text-[#94a3b8] truncate pr-2">{fname}</span>
                              <span className="font-semibold text-[#e6edf6]">{(share * 100).toFixed(1)}%</span>
                            </div>
                            <div className="h-1.5 rounded-[1px] bg-[#070b10] border border-[#1f2d40] overflow-hidden">
                              <div style={impStyle} className="importance-bar-fill h-full bg-sky-400" />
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

      <footer className="max-w-[1400px] w-full mx-auto px-4 sm:px-6 py-3.5 font-mono-tech text-[11px] text-[#7c8ea6] flex flex-wrap items-center justify-between gap-2 border-t border-[#1a2636]">
        <span>TAILGRAPH OCC // STATELESS LIGHTGBM + IN-MEMORY ROTATION GRAPH</span>
        <span>ZERO EXTERNAL DB · VERCEL SERVERLESS (&lt;250 MB)</span>
      </footer>
    </div>
  );
}
