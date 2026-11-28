export type DataSourceMode = 'replay' | 'live';
export type LegStatus = 'landed' | 'en_route' | 'scheduled';
export type SlackStatus = 'healthy' | 'tight' | 'deficit';
export type RiskTier = 'low' | 'moderate' | 'high' | 'severe';

export interface LegRiskScore {
  leg_number: number;
  flight_id: string;
  tail_num: string;
  carrier: string;
  aircraft_type: string;
  origin: string;
  dest: string;
  sched_dep_utc: string;
  sched_arr_utc: string;
  est_dep_utc: string;
  est_arr_utc: string;
  sched_block_min: number;
  status: LegStatus;
  observed_dep_delay_min: number | null;
  observed_arr_delay_min: number | null;
  upstream_delay_input_min: number;
  turnaround_slack_min: number;
  effective_slack_min: number;
  absorbed_delay_min: number;
  slack_status: SlackStatus;
  prob_delay_15: number;
  prob_delay_45: number;
  p10_delay_min: number;
  p50_delay_min: number;
  p90_delay_min: number;
  risk_tier: RiskTier;
  features: Record<string, number>;
}

export interface ChainRiskResponse {
  tail_num: string;
  mode: DataSourceMode;
  provider_label: string;
  live_api_configured: boolean;
  reference_clock_utc: string;
  carrier: string;
  aircraft_type: string;
  headline: string;
  total_legs: number;
  max_prob_delay_15: number;
  max_prob_delay_45: number;
  peak_p50_delay_min: number;
  peak_p90_delay_min: number;
  total_slack_absorbed_min: number;
  legs: LegRiskScore[];
}

export interface FlightRiskResponse {
  flight_id: string;
  tail_num: string;
  mode: DataSourceMode;
  provider_label: string;
  live_api_configured: boolean;
  reference_clock_utc: string;
  target_leg: LegRiskScore;
  upstream_legs: LegRiskScore[];
  downstream_legs: LegRiskScore[];
}

export interface HourlyCongestionPoint {
  hour_utc: number;
  label: string;
  scheduled_movements: number;
  congestion_ratio: number;
  delayed_inbound_share: number;
}

export interface HubDepartureSummary {
  flight_id: string;
  tail_num: string;
  carrier: string;
  dest: string;
  sched_dep_utc: string;
  leg_number: number;
  effective_slack_min: number;
  prob_delay_15: number;
  prob_delay_45: number;
  p50_delay_min: number;
  p90_delay_min: number;
  risk_tier: RiskTier;
  status: LegStatus;
}

export interface HubCongestionResponse {
  iata: string;
  mode: DataSourceMode;
  provider_label: string;
  live_api_configured: boolean;
  reference_clock_utc: string;
  current_1h_movements: number;
  baseline_median_hourly: number;
  congestion_ratio: number;
  inbound_delay_rate_1h: number;
  delayed_inbound_count_1h: number;
  total_inbound_count_1h: number;
  active_tails_count: number;
  hourly_profile: HourlyCongestionPoint[];
  departures: HubDepartureSummary[];
}

export interface FeaturedTailMeta {
  tail_num: string;
  carrier: string;
  aircraft_type: string;
  headline: string;
  primary_hub: string;
}

export interface CatalogResponse {
  mode: DataSourceMode;
  provider_label: string;
  live_api_configured: boolean;
  reference_clock_utc: string;
  min_clock_utc: string;
  max_clock_utc: string;
  featured_tails: FeaturedTailMeta[];
  supported_hubs: string[];
  available_tails: string[];
  sample_flights: string[];
  model_card: {
    feature_names: string[];
    conformal_cqr: {
      target_coverage: number;
      q_hat_80_min: number;
      uncalibrated_test_coverage_80: number;
      calibrated_test_coverage_80: number;
      median_interval_width_min: number;
    };
    test_metrics: {
      n_train: number;
      n_calibration: number;
      n_test: number;
      auc_delay_15: number;
      auc_delay_45: number;
      brier_delay_15: number;
      mae_p50_min: number;
    };
    feature_importance: Record<string, number>;
    ablations: Record<string, Record<string, number>>;
    zero_shot_hub_transfer: {
      held_out_hubs: string[];
      n_unseen_hub_test_flights: number;
      metrics: Record<string, number>;
    };
  };
}

export interface ReplayStepResponse {
  previous_clock_utc: string;
  reference_clock_utc: string;
  min_clock_utc: string;
  max_clock_utc: string;
  landed_flights: number;
  en_route_flights: number;
  scheduled_flights: number;
  chain: ChainRiskResponse | null;
  hub: HubCongestionResponse | null;
}
