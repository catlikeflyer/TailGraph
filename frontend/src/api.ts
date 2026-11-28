import type {
  CatalogResponse,
  ChainRiskResponse,
  DataSourceMode,
  FlightRiskResponse,
  HubCongestionResponse,
  ReplayStepResponse,
} from './types';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

function buildParams(params: Record<string, string | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v) sp.set(k, v);
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : '';
}

export function getCatalog(mode: DataSourceMode, clockUtc?: string): Promise<CatalogResponse> {
  return fetchJson<CatalogResponse>(`/api/catalog${buildParams({ mode, clock_utc: clockUtc })}`);
}

export function getChainRisk(
  tailNum: string,
  mode: DataSourceMode,
  hubIata?: string,
  clockUtc?: string,
): Promise<ChainRiskResponse> {
  return fetchJson<ChainRiskResponse>(
    `/api/chain/${encodeURIComponent(tailNum)}${buildParams({
      mode,
      hub_iata: hubIata,
      clock_utc: clockUtc,
    })}`,
  );
}

export function getFlightRisk(
  flightId: string,
  mode: DataSourceMode,
  hubIata?: string,
  clockUtc?: string,
): Promise<FlightRiskResponse> {
  return fetchJson<FlightRiskResponse>(
    `/api/flight/${encodeURIComponent(flightId)}/risk${buildParams({
      mode,
      hub_iata: hubIata,
      clock_utc: clockUtc,
    })}`,
  );
}

export function getHubCongestion(
  iata: string,
  mode: DataSourceMode,
  clockUtc?: string,
): Promise<HubCongestionResponse> {
  return fetchJson<HubCongestionResponse>(
    `/api/hub/${encodeURIComponent(iata)}/congestion${buildParams({ mode, clock_utc: clockUtc })}`,
  );
}

export function stepReplayClock(payload: {
  step_minutes?: number;
  current_clock_utc?: string;
  reset?: boolean;
  tail_num?: string;
  hub_iata?: string;
}): Promise<ReplayStepResponse> {
  return fetchJson<ReplayStepResponse>('/api/replay/step', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
