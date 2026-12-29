// SPDX-License-Identifier: Apache-2.0
//! CLI configuration parsing and endpoint normalization for `rsi-pd-router`.

use crate::tidal_controller::TidalConfig;
use clap::Parser;

#[derive(Parser, Debug, Clone)]
#[command(name = "rsi-pd-router", about = "Async Rust State-Asymmetric SR-BRing PD Router")]
pub struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 18510)]
    pub port: u16,
    #[arg(long, num_args = 1..)]
    pub prefiller_hosts: Vec<String>,
    #[arg(long, num_args = 1..)]
    pub prefiller_ports: Vec<String>,
    #[arg(long, num_args = 1..)]
    pub decoder_hosts: Vec<String>,
    #[arg(long, num_args = 1..)]
    pub decoder_ports: Vec<String>,
    #[arg(long, default_value = "")]
    pub prefillers: String,
    #[arg(long, default_value = "")]
    pub decoders: String,
    #[arg(long, default_value = "least_tokens")]
    pub routing_policy: String,
    #[arg(long, default_value_t = 4096)]
    pub prefix_hash_bytes: usize,
    /// Minimum weighted prefix bytes required before pinning to a prefix home (default 512B;
    /// shorter cold prompts route via least-load without false prefix pinning).
    #[arg(long, default_value_t = 512)]
    pub min_prefix_hash_bytes: usize,
    /// Online sliding-window top-1 prefix share to arm automatic hot-prefix fanout (0 = off; e.g. 0.40).
    #[arg(long, default_value_t = 0.0)]
    pub auto_fanout_concentration: f64,
    /// Hysteresis disarm threshold below which online concentration auto-fanout disarms (default 0.25).
    #[arg(long, default_value_t = 0.25)]
    pub auto_fanout_disarm: f64,
    #[arg(long, default_value_t = 16, allow_hyphen_values = true)]
    pub affinity_max_slack: i64,
    #[arg(long, allow_hyphen_values = true)]
    pub prefill_affinity_max_slack: Option<i64>,
    #[arg(long, allow_hyphen_values = true)]
    pub decode_affinity_max_slack: Option<i64>,
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    pub decode_slack_ratio: f64,
    #[arg(long, default_value_t = 64)]
    pub decode_max_num_seqs: i64,
    #[arg(long, default_value_t = false)]
    pub enable_adaptive_decode_slack: bool,
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    pub decode_tpot_slo_ms: f64,
    #[arg(long, default_value_t = 0)]
    pub prefill_backup_depth: usize,
    #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
    pub prefill_backup_max_slack: i64,
    #[arg(long, default_value_t = 1_000_000)]
    pub prefill_shadow_turnover_tokens: i64,
    #[arg(long, default_value_t = 0)]
    pub prefill_fresh_pod_tokens: i64,
    #[arg(long, default_value_t = 1.0)]
    pub p_warm_token_discount: f64,
    #[arg(long, default_value_t = false)]
    pub enable_dual_ledger_prefix: bool,
    #[arg(long, default_value_t = false)]
    pub enable_adaptive_prefill_cost: bool,
    /// V2.15/V2.16 Hot-Prefix Multi-Replica Auto-Fanout: when every warm replica for a
    /// shared prefix has >= N inflight requests (e.g. N=1 or 2 for global cockpit prompts),
    /// replicate onto the lightest non-replica slot up to full pool width. Default 0 = off.
    #[arg(long, default_value_t = 0)]
    pub hot_prefix_fanout_reqs: i64,
    /// V2.16 optional Decode-side override for hot-prefix auto-fanout (defaults to
    /// `--hot-prefix-fanout-reqs` when omitted so concurrent shared prefixes never pin 1 D card).
    #[arg(long)]
    pub decode_hot_prefix_fanout_reqs: Option<i64>,
    #[arg(long, default_value_t = 2048)]
    pub p_chunk_prefix_bytes: usize,
    #[arg(long, default_value_t = 0)]
    pub max_model_len: usize,
    #[arg(long, default_value_t = 64)]
    pub max_body_mb: usize,
    #[arg(long, default_value_t = 0)]
    pub long_request_token_threshold: i64,
    #[arg(long, default_value_t = 0)]
    pub long_request_max_inflight: usize,
    #[arg(long, default_value_t = 0)]
    pub long_request_p_slots: usize,
    #[arg(long, default_value_t = 0)]
    pub decode_backup_depth: usize,
    #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
    pub decode_backup_max_slack: i64,
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    pub decode_backup_slack_ratio: f64,
    #[arg(long, default_value_t = 1_000_000)]
    pub decode_shadow_turnover_tokens: i64,
    #[arg(long, default_value_t = 0)]
    pub decode_fresh_pod_tokens: i64,
    #[arg(long, default_value_t = false)]
    pub strip_d_messages: bool,
    #[arg(long, default_value_t = false)]
    pub emit_p_first_token: bool,
    #[arg(long, default_value_t = false)]
    pub reuse_prefilled_tokens: bool,
    #[arg(long, default_value_t = false)]
    pub no_timing_log: bool,
    /// V2.17 lean guardrail: abort hung Decode SSE streams if no bytes arrive for N seconds (0 = off).
    /// Prior art: lightweight single-node adaptation of InferTurbo/RouteServer HangChecker (Apache-2.0).
    #[arg(long, default_value_t = 0)]
    pub decode_token_stall_timeout_secs: u64,
    /// V2.17 lean guardrail: transient backoff window (secs) for a P/D slot after connect/5xx/stall (0 = off).
    /// Prior art: lightweight adaptation of InferTurbo/RouteServer LinkdownChecker/PDLinkBlacklist (Apache-2.0).
    #[arg(long, default_value_t = 0)]
    pub link_backoff_secs: u64,
    /// V2.17 lean L2 DRAM exclusive-hit scoring weight in [0.0, 1.0] (0.0 = L1 HBM only).
    /// Prior art: exclusive tiered hit scoring inspired by InferTurbo/RouteServer conductor-cache-aware (Apache-2.0).
    #[arg(long, default_value_t = 0.0)]
    pub l2_hit_credit_weight: f64,
    /// V2.18 opt-in closed-loop automatic tidal P<->D role rebind controller (default false).
    #[arg(long, default_value_t = false)]
    pub auto_rebind_enabled: bool,
    /// Allow all endpoints to be swing-eligible when `--auto-rebind-swing-endpoints` is empty (kv_both-only clusters).
    #[arg(long, default_value_t = false)]
    pub auto_rebind_allow_all: bool,
    /// Comma-separated `host:port` list of `kv_both`-capable swing endpoints eligible for auto P<->D rebind.
    #[arg(long, default_value = "")]
    pub auto_rebind_swing_endpoints: String,
    #[arg(long, default_value_t = 2)]
    pub auto_rebind_min_p: usize,
    #[arg(long, default_value_t = 2)]
    pub auto_rebind_min_d: usize,
    #[arg(long, default_value_t = 1000)]
    pub auto_rebind_interval_ms: u64,
    #[arg(long, default_value_t = 15)]
    pub auto_rebind_cooldown_secs: u64,
    #[arg(long, default_value_t = 3)]
    pub auto_rebind_sustain_ticks: usize,
    /// Opt-in P->D override for sustain ticks (asymmetric hysteresis; defaults to `--auto-rebind-sustain-ticks`).
    #[arg(long)]
    pub auto_rebind_sustain_ticks_p2d: Option<usize>,
    /// Opt-in P->D override for cooldown seconds (asymmetric hysteresis; defaults to `--auto-rebind-cooldown-secs`).
    #[arg(long)]
    pub auto_rebind_cooldown_secs_p2d: Option<u64>,
    #[arg(long, default_value_t = 20)]
    pub auto_rebind_drain_timeout_secs: u64,
    /// Optional multiplier for drain-aware dynamic cooldown `max(cooldown, mult * EMA(T_drain))` (0.0 = off).
    #[arg(long, default_value_t = 0.0)]
    pub auto_rebind_drain_cooldown_mult: f64,
    #[arg(long, default_value_t = 12000)]
    pub auto_rebind_p_overload_tokens: i64,
    #[arg(long, default_value_t = 20)]
    pub auto_rebind_d_overload_reqs: i64,
    #[arg(long, default_value_t = 0.35)]
    pub auto_rebind_idle_ratio: f64,
    /// Opt-in TPOT-headroom donor ratio in (0, 0.85] (0.0 = off): when P is overloaded and live
    /// Decode EWMA TPOT <= ratio * decode_tpot_slo_ms with projected post-donation D load <= 0.85 * d_overload_reqs,
    /// allow Decode to donate a swing die to Prefill even above `idle_ratio`.
    #[arg(long, default_value_t = 0.0)]
    pub auto_rebind_tpot_donor_ratio: f64,
    /// Opt-in idle home-topology restoration target Prefill count (default None = off).
    /// When total inflight requests & queues stay 0 for `--auto-rebind-idle-home-ticks`,
    /// smoothly rebind a swing backend back toward this steady-state Prefill count.
    #[arg(long)]
    pub auto_rebind_idle_home_p: Option<usize>,
    /// Consecutive zero-inflight ticks required before idle home-topology restoration triggers (default 6).
    #[arg(long, default_value_t = 6)]
    pub auto_rebind_idle_home_ticks: u64,
    /// Opt-in QoS admission shedding for `X-Priority: bulk|low` when mean active Prefill tokens exceed cap (0 = off).
    #[arg(long, default_value_t = 0)]
    pub admission_bulk_max_p_tokens: i64,
    /// Opt-in QoS admission shedding for `X-Priority: bulk|low` when mean active Decode reqs exceed cap (0 = off).
    #[arg(long, default_value_t = 0)]
    pub admission_bulk_max_d_reqs: i64,
    /// Opt-in hardware-agnostic QoS shedding for `X-Priority: bulk|low` when live Decode EWMA TPOT exceeds cap in ms (0 = off).
    #[arg(long, default_value_t = 0.0)]
    pub admission_bulk_max_tpot_ms: f64,
    /// Opt-in automatic SJF (Shortest-Job-First) vLLM `priority` injection based on estimated prompt length (default false).
    /// Injects `-20` (short <=512 tok), `-10` (medium <=2048 tok), or `0` (long >2048 tok) only if caller omitted `priority`.
    #[arg(long, default_value_t = false)]
    pub auto_sjf_priority: bool,
}

#[derive(Clone)]
pub struct ResolvedConfig {
    pub routing_policy: String,
    pub prefix_hash_bytes: usize,
    pub min_prefix_hash_bytes: usize,
    pub auto_fanout_concentration: f64,
    pub auto_fanout_disarm: f64,
    pub affinity_max_slack: i64,
    pub p_affinity_max_slack: i64,
    pub p_backup_depth: usize,
    pub p_backup_max_slack: i64,
    pub p_shadow_turnover_tokens: i64,
    pub p_fresh_pod_tokens: i64,
    pub p_warm_token_discount: f64,
    pub p_dual_ledger_prefix: bool,
    pub p_cost_anchored: bool,
    pub p_hot_prefix_fanout_reqs: i64,
    pub p_chunk_prefix_bytes: usize,
    pub max_model_len: usize,
    pub max_body_bytes: usize,
    pub long_request_token_threshold: i64,
    pub long_request_max_inflight: usize,
    pub long_request_p_slots: usize,
    pub d_affinity_max_slack: i64,
    pub d_slack_ratio: f64,
    pub d_max_num_seqs: i64,
    pub d_adaptive_slack: bool,
    pub d_tpot_slo_ms: f64,
    pub d_backup_depth: usize,
    pub d_backup_max_slack: i64,
    pub d_backup_slack_ratio: f64,
    pub d_shadow_turnover_tokens: i64,
    pub d_fresh_pod_tokens: i64,
    pub d_hot_prefix_fanout_reqs: i64,
    pub strip_d_messages: bool,
    pub emit_p_first_token: bool,
    pub reuse_prefilled_tokens: bool,
    pub timing_log: bool,
    pub decode_token_stall_timeout_secs: u64,
    pub link_backoff_secs: u64,
    pub l2_hit_credit_weight: f64,
    pub admission_bulk_max_p_tokens: i64,
    pub admission_bulk_max_d_reqs: i64,
    pub admission_bulk_max_tpot_ms: f64,
    pub auto_sjf_priority: bool,
    pub tidal: TidalConfig,
}

impl ResolvedConfig {
    pub fn from_args(args: &Args) -> Self {
        let p_slack = args.prefill_affinity_max_slack.unwrap_or(args.affinity_max_slack);
        let d_slack = if let Some(v) = args.decode_affinity_max_slack {
            v
        } else if args.decode_slack_ratio > 0.0 {
            ((args.decode_slack_ratio * args.decode_max_num_seqs as f64).round() as i64).max(2)
        } else if args.enable_adaptive_decode_slack {
            ((0.375 * args.decode_max_num_seqs as f64).round() as i64).max(4)
        } else {
            args.affinity_max_slack
        };
        Self {
            routing_policy: args.routing_policy.clone(),
            prefix_hash_bytes: args.prefix_hash_bytes,
            min_prefix_hash_bytes: args.min_prefix_hash_bytes,
            auto_fanout_concentration: args.auto_fanout_concentration.clamp(0.0, 1.0),
            auto_fanout_disarm: args.auto_fanout_disarm.clamp(0.0, 1.0),
            affinity_max_slack: args.affinity_max_slack,
            p_affinity_max_slack: p_slack,
            p_backup_depth: args.prefill_backup_depth,
            p_backup_max_slack: args.prefill_backup_max_slack,
            p_shadow_turnover_tokens: args.prefill_shadow_turnover_tokens.max(1),
            p_fresh_pod_tokens: args.prefill_fresh_pod_tokens.max(0),
            p_warm_token_discount: args.p_warm_token_discount.clamp(0.1, 1.0),
            p_dual_ledger_prefix: args.enable_dual_ledger_prefix,
            p_cost_anchored: args.enable_adaptive_prefill_cost,
            p_hot_prefix_fanout_reqs: args.hot_prefix_fanout_reqs.max(0),
            p_chunk_prefix_bytes: args.p_chunk_prefix_bytes.max(256),
            max_model_len: args.max_model_len,
            max_body_bytes: args.max_body_mb.max(2).saturating_mul(1024 * 1024),
            long_request_token_threshold: args.long_request_token_threshold.max(0),
            long_request_max_inflight: args.long_request_max_inflight,
            long_request_p_slots: args.long_request_p_slots,
            d_affinity_max_slack: d_slack,
            d_slack_ratio: args.decode_slack_ratio,
            d_max_num_seqs: args.decode_max_num_seqs.max(1),
            d_adaptive_slack: args.enable_adaptive_decode_slack,
            d_tpot_slo_ms: args.decode_tpot_slo_ms,
            d_backup_depth: args.decode_backup_depth,
            d_backup_max_slack: args.decode_backup_max_slack,
            d_backup_slack_ratio: args.decode_backup_slack_ratio,
            d_shadow_turnover_tokens: args.decode_shadow_turnover_tokens.max(1),
            d_fresh_pod_tokens: args.decode_fresh_pod_tokens.max(0),
            d_hot_prefix_fanout_reqs: args
                .decode_hot_prefix_fanout_reqs
                .unwrap_or(args.hot_prefix_fanout_reqs)
                .max(0),
            strip_d_messages: args.strip_d_messages,
            emit_p_first_token: args.emit_p_first_token,
            reuse_prefilled_tokens: args.reuse_prefilled_tokens,
            timing_log: !args.no_timing_log,
            decode_token_stall_timeout_secs: args.decode_token_stall_timeout_secs,
            link_backoff_secs: args.link_backoff_secs,
            l2_hit_credit_weight: args.l2_hit_credit_weight.clamp(0.0, 1.0),
            admission_bulk_max_p_tokens: args.admission_bulk_max_p_tokens.max(0),
            admission_bulk_max_d_reqs: args.admission_bulk_max_d_reqs.max(0),
            admission_bulk_max_tpot_ms: args.admission_bulk_max_tpot_ms.max(0.0),
            auto_sjf_priority: args.auto_sjf_priority,
            tidal: TidalConfig {
                enabled: args.auto_rebind_enabled,
                allow_all: args.auto_rebind_allow_all,
                swing_endpoints: parse_optional_endpoints(&args.auto_rebind_swing_endpoints),
                min_p: args.auto_rebind_min_p.max(1),
                min_d: args.auto_rebind_min_d.max(1),
                interval_ms: args.auto_rebind_interval_ms.max(200),
                cooldown_secs: args.auto_rebind_cooldown_secs,
                sustain_ticks: args.auto_rebind_sustain_ticks.max(1),
                p2d_sustain_ticks: args.auto_rebind_sustain_ticks_p2d.map(|v| v.max(1)),
                p2d_cooldown_secs: args.auto_rebind_cooldown_secs_p2d,
                drain_timeout_secs: args.auto_rebind_drain_timeout_secs.max(1),
                drain_cooldown_mult: args.auto_rebind_drain_cooldown_mult.max(0.0),
                p_overload_tokens: args.auto_rebind_p_overload_tokens.max(1),
                d_overload_reqs: args.auto_rebind_d_overload_reqs.max(1),
                d_tpot_slo_ms: args.decode_tpot_slo_ms,
                idle_ratio: args.auto_rebind_idle_ratio.clamp(0.05, 0.95),
                tpot_donor_ratio: args.auto_rebind_tpot_donor_ratio.clamp(0.0, 0.85),
                idle_home_p: args.auto_rebind_idle_home_p,
                idle_home_ticks: args.auto_rebind_idle_home_ticks.max(1),
            },
        }
    }
}

pub fn parse_optional_endpoints(hp_list: &str) -> Vec<(String, u16)> {
    let mut out = Vec::new();
    for item in hp_list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((h, p)) = item.rsplit_once(':') {
            if let Ok(port) = p.parse::<u16>() {
                out.push((h.to_owned(), port));
            }
        }
    }
    out
}

pub fn parse_endpoints(hp_list: &str, hosts: &[String], ports: &[String], fallback_port: u16) -> Vec<(String, u16)> {
    let mut out = Vec::new();
    if !hp_list.trim().is_empty() {
        for item in hp_list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((h, p)) = item.rsplit_once(':') {
                if let Ok(port) = p.parse::<u16>() {
                    out.push((h.to_owned(), port));
                }
            }
        }
    } else {
        let flat_hosts: Vec<String> = hosts
            .iter()
            .flat_map(|s| s.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        let flat_ports: Vec<u16> = ports
            .iter()
            .flat_map(|s| s.split(','))
            .map(str::trim)
            .filter_map(|s| s.parse::<u16>().ok())
            .collect();
        for (idx, port) in flat_ports.into_iter().enumerate() {
            let h = flat_hosts
                .get(idx)
                .or_else(|| flat_hosts.first())
                .cloned()
                .unwrap_or_else(|| "127.0.0.1".to_owned());
            out.push((h, port));
        }
    }
    if out.is_empty() {
        out.push(("127.0.0.1".to_owned(), fallback_port));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_negative_slack_and_v215_cli_flags_parse() {
        let a = Args::try_parse_from([
            "rsi-pd-router",
            "--prefiller-ports", "22110,22111",
            "--decoder-ports", "22210,22211",
            "--routing-policy", "dual_balanced",
            "--prefill-affinity-max-slack", "-1",
            "--decode-affinity-max-slack", "-1",
            "--decode-tpot-slo-ms", "-1.0",
            "--enable-dual-ledger-prefix",
            "--enable-adaptive-prefill-cost",
            "--hot-prefix-fanout-reqs", "2",
            "--max-model-len", "1048576",
            "--long-request-token-threshold", "32768",
            "--long-request-max-inflight", "2",
            "--long-request-p-slots", "1",
        ])
        .expect("must parse negative slack and V2.15 flags");
        assert_eq!(a.prefill_affinity_max_slack, Some(-1));
        assert_eq!(a.decode_affinity_max_slack, Some(-1));
        assert_eq!(a.hot_prefix_fanout_reqs, 2);
        let cfg = ResolvedConfig::from_args(&a);
        assert!(cfg.p_cost_anchored);
        assert_eq!(cfg.p_hot_prefix_fanout_reqs, 2);
        assert_eq!(cfg.d_hot_prefix_fanout_reqs, 2);
        assert_eq!(cfg.max_model_len, 1_048_576);
        assert_eq!(cfg.max_body_bytes, 64 * 1024 * 1024);

        let b = Args::try_parse_from([
            "rsi-pd-router",
            "--hot-prefix-fanout-reqs", "1",
            "--decode-hot-prefix-fanout-reqs", "0",
        ])
        .expect("must parse explicit decode fanout override");
        let cfg_b = ResolvedConfig::from_args(&b);
        assert_eq!(cfg_b.p_hot_prefix_fanout_reqs, 1);
        assert_eq!(cfg_b.d_hot_prefix_fanout_reqs, 0);
        assert_eq!(cfg_b.tidal.p2d_sustain_ticks, None);
        assert_eq!(cfg_b.tidal.p2d_cooldown_secs, None);
        assert_eq!(cfg_b.tidal.idle_home_p, None);
        assert_eq!(cfg_b.tidal.idle_home_ticks, 6);

        let c = Args::try_parse_from([
            "rsi-pd-router",
            "--auto-rebind-enabled",
            "--auto-rebind-sustain-ticks", "4",
            "--auto-rebind-cooldown-secs", "4",
            "--auto-rebind-sustain-ticks-p2d", "6",
            "--auto-rebind-cooldown-secs-p2d", "8",
            "--auto-rebind-idle-home-p", "5",
            "--auto-rebind-idle-home-ticks", "8",
        ])
        .expect("must parse opt-in asymmetric P->D hysteresis and idle home flags");
        let cfg_c = ResolvedConfig::from_args(&c);
        assert_eq!(cfg_c.tidal.sustain_ticks, 4);
        assert_eq!(cfg_c.tidal.cooldown_secs, 4);
        assert_eq!(cfg_c.tidal.p2d_sustain_ticks, Some(6));
        assert_eq!(cfg_c.tidal.p2d_cooldown_secs, Some(8));
        assert_eq!(cfg_c.tidal.idle_home_p, Some(5));
        assert_eq!(cfg_c.tidal.idle_home_ticks, 8);
    }
}
