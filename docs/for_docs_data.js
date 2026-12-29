// Auto-generated from docs/series/ + docs/run_manifests_index.json by infer_rsi.graph_lifecycle.for_docs_parser.
// Single Source of Truth: edit docs/series/ or run_manifests_index.json and re-export; never hand-edit.
window.FOR_DOCS_DATA = {
  "schema_version": "2.0",
  "sources": [
    "docs/series/index.html",
    "docs/series/scorecard_data.js",
    "docs/run_manifests_index.json"
  ],
  "cc_v2_leaderboard": {
    "workload_sha": "",
    "default_load": "all_hw",
    "load_keys": [
      "all_hw",
      "a5_main036",
      "a3_16die",
      "h800_dp8",
      "c96",
      "a3_c48",
      "a3_c64"
    ],
    "entry_count": 3,
    "total_cohort_entries": 113,
    "all_hw_entry_ids": [
      "h800_v21_h1_repro_5p3d_c64",
      "a5_v21_s35_s36_6r_mean_c112",
      "a3_v21_s61a_16die_3f26_w14_zerocopy_swing2_vit5b_pmbt6k4_c96"
    ],
    "protocol_summary": ""
  },
  "general": {
    "sla_capacity": [
      {
        "load_key": "all_hw",
        "entry_id": "h800_v21_h1_repro_5p3d_c64",
        "hw": "nvidia_h800_141g_8die · 5P+3D NixlConnector (Single-Arm Cold-Boot Isolated, MTP=2 @ c=64)",
        "scene": "NVIDIA H800 · 8 张物理卡 (5P+3D 单臂冷起隔离 MTP=2 @ c=64 · Nixl · 0 错)",
        "ctx": "32K (CC-Bench v2 · all_hw)",
        "sla": "SLA 达标 88.6% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 8.4 ms",
        "goodput": "综合 91.3 (S) · 均 3.66 QPS/die"
      },
      {
        "load_key": "all_hw",
        "entry_id": "a5_v21_s35_s36_6r_mean_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1) (6-round mean)",
        "scene": "Atlas A5 · 8 张物理卡 (v0.36.0 S35+S36 6 轮冠军 75.97 B / S36 峰值 76.57 B · D_REQS=36 · MTP=1 @ c=112 · 0 错)",
        "ctx": "32K (CC-Bench v2 · all_hw)",
        "sla": "SLA 达标 79.5% · 0 错",
        "users": "c=112 (14 req/die) · 10080 reqs",
        "utps": "均值 TPOT95 11.6 ms",
        "goodput": "综合 79.1 (B) · 均 3.75 QPS/die"
      },
      {
        "load_key": "all_hw",
        "entry_id": "a3_v21_s61a_16die_3f26_w14_zerocopy_swing2_vit5b_pmbt6k4_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s57_champion + PREFILL_MBT=6400 + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-ZeroCopy(ecca139fd5) + ViT-5Bucket(256,512,1024,4096,8192)",
        "scene": "Atlas A3 · 真 8 张物理卡/16 Die (S61A 新王 69.91 C med / 8s 67.40 C · MBT=6400 + ViT-5B + SWING=2 @ c=96 · 0 错)",
        "ctx": "32K (CC-Bench v2 · all_hw)",
        "sla": "SLA 达标 79.7% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.4 ms",
        "goodput": "综合 71.0 (B) · 均 0.98 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s42_main036_20261229_p9_aicore_only_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0)",
        "scene": "S42 · 纯 AI Core 核级基座（独立 76.13 B · 7s/8s Tput 73.24/72.56 & Eff 67.88/66.69 双新高 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 79.4% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.4 ms",
        "goodput": "综合 85.3 (A) · 均 3.86 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s36_main036_20261229_vit3b_pdecouple_mtp1_d36_r2_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36, R2) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "新纪录冠军 · S36（D_REQS=36 R2 · 独立 76.57 B / 8s 74.46 B · SLA 80.32 · tidal sp=1.1% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 80.3% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.6 ms",
        "goodput": "综合 85.2 (A) · 均 3.75 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s31_main036_vit3b_pdecouple_mtp1_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 v0.36.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "MTP=1 冠军 · S31（3桶ViT图 + Prefill解耦 + MTP=1 @ c=112 · 独立 76.00 B · Eff 67.86 新高 · TPOT 9.7–11.6ms · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 79.2% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 10.9 ms",
        "goodput": "综合 85.0 (A) · 均 3.79 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s21a_main036_fullopt_pr28296_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D_v036_surgical_v2_pr28296",
        "scene": "步 4 · v0.36.0 全栈新王（#28296 QSA 原地草稿元数据刷新 + ngex=false · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 79.8% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 12.0 ms",
        "goodput": "综合 85.0 (A) · 均 3.77 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s20_main036_fullopt_fasttidal_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D_v036_surgical_v1",
        "scene": "步 2 · v0.36.0 + 11 文件最小手术包（#28171 + O31 + Mooncake kv_both + FastTidal · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 78.8% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.9 ms",
        "goodput": "综合 84.6 (A) · 均 3.71 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s35_s36_6r_mean_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1) (6-round mean)",
        "scene": "六轮冠军 · S35+S36 均值（cf2214b04 + MTP=1 + D_REQS=36 · 独立 75.97 B / 8s 73.78 B · 11,424 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 79.5% · 0 错",
        "users": "c=112 (14 req/die) · 10080 reqs",
        "utps": "均值 TPOT95 11.6 ms",
        "goodput": "综合 84.5 (A) · 均 3.75 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s40_main036_20261229_vit3b_pdecouple_mtp1_d36_6p2d_c112",
        "hw": "atlas_a5_950dt_8die · 6P+2D Elastic FastTidal(SWING=3, 4/4, d_reqs=36, min_p=4, init=pd_6p2d) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "S40 · 初始拓扑 pd_6p2d（独立 75.94 B / 8s 74.07 B Tput/Eff 新高 · hotspot 56.65 sp=4.5% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 79.3% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.7 ms",
        "goodput": "综合 84.4 (A) · 均 3.70 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s34_main036_20261229_vit3b_pdecouple_mtp1_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "S34 · 2026-12-29 主线镜像(cf2214b04, #28881) + MTP=1 冠军栈（独立 75.95 B / 8s 73.69 B · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 79.5% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 84.3 (A) · 均 3.79 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s31_s33_6r_mean_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 v0.36.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1) (6-round mean S31+S33)",
        "scene": "MTP=1 六轮均值 · S31+S33（3桶ViT图 + 解耦 + MTP=1 · 独立 75.62 B · Eff 67.81 六轮新高 · 11,424 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 78.8% · 0 错",
        "users": "c=112 (14 req/die) · 10080 reqs",
        "utps": "均值 TPOT95 11.2 ms",
        "goodput": "综合 84.3 (A) · 均 3.80 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s21a_s27_6r_mean_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 + #28171 + O31 + kv_both + EC=0 (v0.36.0, 6-round mean)",
        "scene": "通用冠军 · S21a+S27 六轮均值（#28296 + ngex=false · 11,424 reqs 0 错 · S27 medium）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 78.9% · 0 错",
        "users": "c=112 (14 req/die) · 10080 reqs",
        "utps": "均值 TPOT95 11.9 ms",
        "goodput": "综合 84.3 (A) · 均 3.72 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s28_main036_pr28296_vit3b_pdecouple_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 + 3-Bucket ViT CG [1024,4096,8192] + Prefill Decouple (v0.36.0)",
        "scene": "多模态 opt-in · S28（3桶ViT图 [1024,4096,8192] + Prefill解耦 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 79.4% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.8 ms",
        "goodput": "综合 84.0 (A) · 均 3.72 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s35_main036_20261229_vit3b_pdecouple_mtp1_d36_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "S35 · 单变量 AUTO_REBIND_D_REQS=36 R1（独立 75.35 B · Eff 67.75 · 多模态 92.27 S · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 78.6% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 83.7 (A) · 均 3.74 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s27_main036_fullopt_pr28296_r2_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 + #28171 + O31 + kv_both + EC=0 (v0.36.0, r2 conf=medium)",
        "scene": "步 4b · S27 复验锚点（#28296 + ngex=false · conf=medium · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 78.1% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.8 ms",
        "goodput": "综合 83.6 (A) · 均 3.67 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s33_main036_vit3b_pdecouple_mtp1_r2_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 v0.36.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1) R2",
        "scene": "MTP=1 复测 · S33（S31 100% 同配 R2 · 独立 75.21 B / 8场景 73.02 B · 多模态 96.7% sp=6.7% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 78.4% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 83.6 (A) · 均 3.80 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s21b_main036_pr28296_ngex_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D_v036_surgical_v2_ngex",
        "scene": "步 3 · v0.36.0 + 手术包 v2（#28296 + npugraph_ex=true · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 77.9% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 83.5 (A) · 均 3.60 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s28_s29_6r_mean_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 + 3-Bucket ViT CG + Prefill Decouple (v0.36.0, 6-round mean)",
        "scene": "多模态 opt-in 六轮均值 · S28+S29（adv_multimodal +2.7pp · 11,424 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 78.1% · 0 错",
        "users": "c=112 (14 req/die) · 10080 reqs",
        "utps": "均值 TPOT95 11.7 ms",
        "goodput": "综合 83.2 (A) · 均 3.67 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s42_s44_6r_mean_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0) R2 (6-round mean)",
        "scene": "S42+S44 六轮均值（纯 AI Core 基座 · 独立 74.51 B / 8s 72.44 B · 11,424 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 77.5% · 0 错",
        "users": "c=112 (14 req/die) · 10080 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 82.5 (A) · 均 3.81 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s41_main036_20261229_p9_aicore_purep_gdnckpt_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 AI Core (qsa_meta + torch.where) + pure_p gdn_internal_prefill_checkpoints (A5 chunk32)",
        "scene": "S41 · A5 高并发 pure_p gdn_ckpt 负结果实证（独立 74.73 B · 14 req/die 峰值 -19% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 78.0% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.3 ms",
        "goodput": "综合 82.4 (A) · 均 3.77 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s29_main036_pr28296_vit3b_pdecouple_r2_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 + 3-Bucket ViT CG [1024,4096,8192] + Prefill Decouple (v0.36.0 r2)",
        "scene": "多模态 opt-in · S29 复验（3桶ViT图 + Prefill解耦 r2 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 76.8% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.6 ms",
        "goodput": "综合 82.3 (A) · 均 3.62 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s38_main036_20261229_vit3b_pdecouple_mtp1_d36_minp5_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36, min_p=5) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "S38 · MIN_P=5 消融（独立 74.56 B · 破案 r=1 kv_both 首次 D→P 冷切 Prefill 真凶 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 77.6% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.8 ms",
        "goodput": "综合 82.1 (A) · 均 3.67 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s46_main036_20261229_p11_aicore_sortfree_ft6_8_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 6/8, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0) + Phase-10 gdn_attn_builder sort-free (c871026b78)",
        "scene": "S46 · FastTidal ft=6/8（独立 73.38 B · 创 short_chat 91.73 S / batch 89.95 A / mm 93.32 S 三新高 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 75.6% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 10.9 ms",
        "goodput": "综合 81.4 (A) · 均 3.84 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s50_main036_20261229_p13_aicore_sortfree_pd4p4d_vit5b_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, min_d=2, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 5-bucket [256,512,1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0) + Phase-10 gdn_attn_builder sort-free (c871026b78)",
        "scene": "S50 · ViT-5B [256,512,1024,4096,8192] 跨代验证（pd_4p4d ft=4/4 · 独立 73.74 B / adv_mm 92.57 S · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 76.6% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 81.4 (A) · 均 3.82 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s32_main036_s27base_novitcg_mtp1_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 v0.36.0) + NoViTCG + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "反向消融 · S32（去3桶ViT图 + MTP=1 · 独立 73.35 B · 较 S31 -2.65 反向实证 ViT 图正收益 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 75.9% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.1 ms",
        "goodput": "综合 80.8 (A) · 均 3.69 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s43_main036_20261229_p10_aicore_sortfree_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0) + Phase-10 gdn_attn_builder sort-free (c871026b78)",
        "scene": "S43 · AI Core + 免排序 GDN PR#29137（独立 73.36 B · 同窗胜 S44 +0.62/+1.06 · short_chat 91.71 S · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 76.3% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 80.7 (A) · 均 3.78 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s52_main036_20261229_p14_asym_ft44_1216_vit5b_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic Asymmetric FastTidal(SWING=3, min_d=2, d2p=4/4, p2d=12/16, drain502-retry, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 5-bucket [256,512,1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0) + Phase-10 gdn_attn_builder sort-free (c871026b78)",
        "scene": "S52 · 非对称迟滞 p2d=12/16 0×502（独立 73.34 B / rebinds=0 静态 6P+2D tidal 仍 37.09 D 确立 5P+3D 重力进入律 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 76.4% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 12.0 ms",
        "goodput": "综合 80.1 (A) · 均 3.68 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s44_main036_20261229_p10_aicore_r2_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0) R2",
        "scene": "S44 · 纯 AI Core 同窗 R2 对照（独立 72.74 B · short_chat 91.57 S 100% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 75.6% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.7 ms",
        "goodput": "综合 79.7 (B) · 均 3.75 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s39_main036_20261229_vit3b_pdecouple_mtp1_d36_5p3d_c112",
        "hw": "atlas_a5_950dt_8die · 5P+3D Elastic FastTidal(SWING=3, 4/4, d_reqs=36, min_p=4, init=pd_5p3d) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "S39 · 初始拓扑 pd_5p3d 消融（独立 72.93 B · b0/b1 预热治愈 code_agent 59.48 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 75.8% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 12.1 ms",
        "goodput": "综合 79.2 (B) · 均 3.57 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s30_main036_vit3b_pdecouple_mtp0_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3) + #28171 Persistent TextGR + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 v0.36.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + DISABLE_MTP=1 (MTP0)",
        "scene": "MTP=0 SLA 峰值 · S30（3桶ViT图 + 解耦 + 省略 speculative-config · 独立 75.32 B · SLA 80.52 新高 · 多模态 100.0% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 80.5% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 15.7 ms",
        "goodput": "综合 79.2 (B) · 均 3.00 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s47_main036_20261229_p12_aicore_sortfree_mind3_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, min_d=3, 4/4, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0) + Phase-10 gdn_attn_builder sort-free (c871026b78)",
        "scene": "S47 · 证伪 MIN_D=3（独立 71.37 B · max_sp 降 2.46× 但 tidal 暴跌至 28.79 D / mixed 80.32 A · 实证依赖 6P+2D · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 73.7% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 10.9 ms",
        "goodput": "综合 79.0 (B) · 均 3.90 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s51_main036_20261229_p14_asym_ft44_68_vit5b_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic Asymmetric FastTidal(SWING=3, min_d=2, d2p=4/4, p2d=6/8, drain502-retry, d_reqs=36) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04) + ViT ACLGraph 5-bucket [256,512,1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 + Phase-9 Pure AI Core (qsa_meta + torch.where, gdn_ckpt=0) + Phase-10 gdn_attn_builder sort-free (c871026b78)",
        "scene": "S51 · Keep-Alive 3s + 响应头前重选 0×502 + 非对称迟滞 d2p=4/4, p2d=6/8（独立 72.36 B / mixed 86.92 A · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 75.3% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.8 ms",
        "goodput": "综合 78.8 (B) · 均 3.71 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s37_main036_20261229_vit3b_pdecouple_mtp1_d48_c112",
        "hw": "atlas_a5_950dt_8die · 4P+4D Elastic FastTidal(SWING=3, 4/4, d_reqs=48) + #28296 QSA Draft Decode + #28171 Persistent TextGR + O31 + MTP_W8A8_LM_HEAD + Mooncake kv_both + weight_nz_mode=2 + multistream_overlap + EC=0 (nightly-main-a5 2026-12-29 cf2214b04: #28881 + triton 3.6.0.post4 + flashinfer 0.1.0 + memfabric 1.5.0) + ViT ACLGraph 3-bucket [1024,4096,8192] + Prefill decouple + SPECULATIVE_TOKENS=1 (MTP1)",
        "scene": "S37 · 倒 U 上界消融 D_REQS=48（独立 70.81 B · -5.76 分锁死 d=36 全局峰值 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 73.2% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.9 ms",
        "goodput": "综合 76.3 (B) · 均 3.49 QPS/die"
      },
      {
        "load_key": "a5_main036",
        "entry_id": "a5_v21_s18_main036_dp8_stock_c96",
        "hw": "atlas_a5_950dt_8die · DP8_EP8_stock_v036",
        "scene": "步 1 · 社区最新 v0.36.0 原生共址基线（DP=8 Stock @ c=96 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a5_main036)",
        "sla": "SLA 达标 36.7% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 111.4 ms",
        "goodput": "综合 30.8 (D) · 均 0.58 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s61a_16die_3f26_w14_zerocopy_swing2_vit5b_pmbt6k4_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s57_champion + PREFILL_MBT=6400 + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-ZeroCopy(ecca139fd5) + ViT-5Bucket(256,512,1024,4096,8192)",
        "scene": "新王 #1 · S61A（PREFILL_MBT=6400 10×640 + ViT-5B + SWING=2 · 独立 69.91 C med / 8s 67.40 C · SLA 79.73 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 79.7% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.4 ms",
        "goodput": "综合 84.8 (A) · 均 0.98 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s57b_16die_3f26_w10_sortfree_swing2_10p_r2_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78)",
        "scene": "S57B · 新纪录！SWING=2 (10纯P) R2（独立 69.69 C / 8s 首破 67.13 C · 潮汐首升 55.38 C · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 79.3% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.7 ms",
        "goodput": "综合 84.6 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s61b_16die_3f26_w14_6feade1e_cpu_part_swing2_vit5b_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s57_champion + PREFILL_MBT=6400 + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-CPUPartSingleH2D(6feade1e48) + ViT-5Bucket(256,512,1024,4096,8192)",
        "scene": "S61B · PR#29137 CPU 免排序单次 H2D 终版(6feade1e48) + MBT=6400（独立 69.68 C med / maxTPOT95 -0.42ms / tidal +1.17 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 79.3% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 84.5 (A) · 均 0.97 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s60b_16die_3f26_w13_zerocopy_swing2_vit5b_pmbt5k_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s57_champion + PREFILL_MBT=5120 + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-ZeroCopy(ecca139fd5) + ViT-5Bucket(256,512,1024,4096,8192)",
        "scene": "S60B · PREFILL_MBT=5120 倒 U 左支（独立 69.42 C med / maxTPOT95 22.15 ms 全系最低 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.8% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 20.7 ms",
        "goodput": "综合 84.5 (A) · 均 0.97 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s57a_s57b_6r_mean_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78) (6-round mean)",
        "scene": "新 6 轮总冠 · S57A+S57B 均值（sort-free + SWING=2 10纯P · 独立 69.53 C / 8s 66.97 C · 9,792 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 79.1% · 0 错",
        "users": "c=96 (6 req/die) · 8640 reqs",
        "utps": "均值 TPOT95 21.8 ms",
        "goodput": "综合 84.4 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s58c_16die_3f26_w11_sortfree_swing2_vit5b_r2_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78) + ViT-5Bucket(256,512,1024,4096,8192)",
        "scene": "S58C · ViT-5B [256,512,1024,4096,8192] R2（独立 69.72 C med / 8s 67.14 C · adv_mm 82.59 A · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 79.5% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.7 ms",
        "goodput": "综合 84.4 (A) · 均 0.96 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s58c_s59a_6r_mean_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78) + ViT-5Bucket(256,512,1024,4096,8192) (6-round mean)",
        "scene": "ViT-5B 6 轮均值 · S58C+S59A（SWING=2 + ViT-5B · 独立 69.58 C / 8s 67.02 C · adv_mm 83.45 A · 9,792 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 79.3% · 0 错",
        "users": "c=96 (6 req/die) · 8640 reqs",
        "utps": "均值 TPOT95 22.1 ms",
        "goodput": "综合 84.2 (A) · 均 0.96 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s57a_16die_3f26_w10_sortfree_swing2_10p_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78)",
        "scene": "S57A · SWING=2 (10纯P+2B+4D) R1（独立 69.36 C med · 8s 66.81 C · 潮汐 54.31 D · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.9% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.8 ms",
        "goodput": "综合 84.1 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s59a_16die_3f26_w12_sortfree_swing2_vit5b_r3_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s57_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78) + ViT-5Bucket(256,512,1024,4096,8192)",
        "scene": "S59A · ViT-5B R3（独立 69.44 C / adv_mm 84.31 A 新高 94.3% SLA · 与 S58C 6r 均值 69.58 C · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 79.1% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 22.4 ms",
        "goodput": "综合 84.0 (A) · 均 0.96 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s59b_16die_3f26_w12_sortfree_zerocopy_swing2_vit5b_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s57_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-ZeroCopy(ecca139fd5) + ViT-5Bucket(256,512,1024,4096,8192)",
        "scene": "S59B · 首个全 8 子集 conf=high!（ZeroCopy ecca139fd5 + ViT-5B + MBT=8192 · 独立 69.33 C high · max_sp=11.0% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.9% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.7 ms",
        "goodput": "综合 83.9 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s54b_16die_3f26_w7_aicore_purep_gdnckpt_r2_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s49a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+where) + GDNInternalPrefillCheckpoints(pure_p:p0..p5_only,R2)",
        "scene": "S54B · 新纪录！Wave-7 pure_p 热缓存 R2（独立 69.31 C medium · 8s 66.73 C · max_sp=16.4% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.9% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.9 ms",
        "goodput": "综合 83.8 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s54a_s54b_6r_mean_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s49a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+where) + GDNInternalPrefillCheckpoints(pure_p:p0..p5_only) (6-round mean)",
        "scene": "冠军封板 · S54A+S54B 六轮均值（AI Core + pure_p gdn_ckpt · 独立 69.06 C med · 9,792 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.5% · 0 错",
        "users": "c=96 (6 req/die) · 8640 reqs",
        "utps": "均值 TPOT95 21.6 ms",
        "goodput": "综合 83.5 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s55b_16die_3f26_w8_purep_vfirst0_sortfree_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:p0..p5_only) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(vllm-ascend#29137, c871026b78)",
        "scene": "S55B · + 免排序 GDN 分区 PR#29137（独立 68.93 C med · batch_decode 80.89 A · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.3% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.4 ms",
        "goodput": "综合 83.3 (A) · 均 0.96 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s54a_16die_3f26_w7_aicore_purep_gdnckpt_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s49a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+where) + GDNInternalPrefillCheckpoints(pure_p:p0..p5_only)",
        "scene": "S54A · Wave-7 pure_p 解耦（仅 p0..p5 开 gdn_ckpt · 独立 68.82 C medium · max_sp=16.8% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.2% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.4 ms",
        "goodput": "综合 83.2 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s55a_16die_3f26_w8_purep_vfirst0_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:p0..p5_only) + VFIRST_FALSE=0(HardwareProfile@4359c9f511)",
        "scene": "S55A · HardwareProfile vfirst=0 零回归验核（独立 68.76 C · short_chat 81.85 A / mixed 78.09 B · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.1% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 83.1 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s56b_16die_3f26_w9_sortfree_swing3_9p_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=3: 9PureP+3kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:9_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78)",
        "scene": "S56B · SWING=3 释放 9 纯 P 卡（独立 68.89 C · 潮汐 52.44 D +3.74 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.4% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 83.1 (A) · 均 0.94 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s55b_s56a_6r_mean_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:p0..p5_only) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78) (6-round mean)",
        "scene": "S55B+S56A 六轮均值（SWING=6 + sort-free · 独立 68.72 C · 9,792 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.1% · 0 错",
        "users": "c=96 (6 req/die) · 8640 reqs",
        "utps": "均值 TPOT95 21.4 ms",
        "goodput": "综合 83.0 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s58a_16die_3f26_w11_sortfree_swing1_11p_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=1: 11PureP+1kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:11_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78)",
        "scene": "S58A · 倒 U 右支证伪 SWING=1 (11纯P+1B+4D · 独立 68.93 C / -0.76 vs S57B · 锁死 SWING=2 · 0 错)",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 78.6% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 22.6 ms",
        "goodput": "综合 83.0 (A) · 均 0.90 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s56a_16die_3f26_w9_sortfree_r2_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s54a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:p0..p5_only) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-Partition(c871026b78)",
        "scene": "S56A · sort-free 热缓存 R2（独立 68.50 C · short_chat 81.79 A sp=1.6% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 77.8% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 82.6 (A) · 均 0.94 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s53b_16die_3f26_w6_aicore_gdnckpt_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s49a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+where) + GDNInternalPrefillCheckpoints(12P+kv_both)",
        "scene": "S53B · S53A + gdn_ckpt=1 全12P+B（独立 68.00 C · 潮汐 53.00 +8.82 · Tput/Eff 新高 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.9% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.3 ms",
        "goodput": "综合 82.3 (A) · 均 0.94 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s53a_16die_3f26_w6_aicore_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s49a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+where)",
        "scene": "S53A · Wave-6 AI_CPU→AI Core（qsa_meta Triton + torch.where · 独立 68.17 C medium · 多模态 86.72 A · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 77.3% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 20.7 ms",
        "goodput": "综合 82.2 (A) · 均 0.96 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s53b_s53c_6r_mean_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s49a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+where) + GDNInternalPrefillCheckpoints(12P+kv_both) (6-round mean)",
        "scene": "S53B+S53C 六轮均值 · gdn_ckpt=1 全12P+B（独立 67.74 C · 潮汐强益/多模态抖动 · 9,792 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.6% · 0 错",
        "users": "c=96 (6 req/die) · 8640 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 81.7 (A) · 均 0.92 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s51a_16die_3f26_s50e_mtp1_auto_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, kv_lease=180) + nightly20261228(3f26482b, #28881+#28874+#28910+#27898) + PRESET=s49a_champion + PureMtpOpt(KVOnly+W8A8LMH) + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-DeviceEventAutoCalib(fa8822f51f) + #27719",
        "scene": "S51A · 2026-12-28 nightly(3f26482b,#28881+#27719) + S50E 冠军栈（独立 67.58 C medium · Tput/Eff 新高 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.5% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 81.4 (A) · 均 0.93 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s51a_s51b_6r_mean_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, kv_lease=180) + nightly20261228(3f26482b, #28881+#28874+#28910+#27898) + PRESET=s49a_champion + PureMtpOpt(KVOnly+W8A8LMH) + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-DeviceEventAutoCalib(fa8822f51f) + #27719 (6-round mean S51A+S51B)",
        "scene": "冠军封板 · S51A+S51B 六轮均值（3f26482b #28881 + MTP=1 + PureMtpOpt + 16/16自标定 · 独立 67.64 C · 9,792 reqs 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.6% · 0 错",
        "users": "c=96 (6 req/die) · 8640 reqs",
        "utps": "均值 TPOT95 21.6 ms",
        "goodput": "综合 81.4 (A) · 均 0.93 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s51b_16die_3f26_s51a_r2_warm_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, kv_lease=180) + nightly20261228(3f26482b, #28881+#28874+#28910+#27898) + PRESET=s49a_champion + PureMtpOpt(KVOnly+W8A8LMH) + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-DeviceEventAutoCalib(fa8822f51f) + #27719",
        "scene": "S51B · 新纪录！2026-12-28 nightly(3f26482b,#28881) + MTP=1 + 16/16自标定 热缓存 R2（独立 67.69 C · 7/8子集极差<=6.9% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.7% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.6 ms",
        "goodput": "综合 81.4 (A) · 均 0.94 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s50e_16die_v036_s50d_r2_fa8822f_auto_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, kv_lease=180) + v0.36.0(f9714e961244) + PRESET=s49a_champion + PureMtpOpt(KVOnly+W8A8LMH) + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-DeviceEventAutoCalib(fa8822f51f)",
        "scene": "S50E · PRESET 同配 MTP=1 + fa8822f51f 16/16设备Event自标定 R2（独立 67.61 C medium · 复现差 0.02 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.6% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.2 ms",
        "goodput": "综合 81.4 (A) · 均 0.95 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s53c_16die_3f26_w6_aicore_gdnckpt_r2_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s49a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+where) + GDNInternalPrefillCheckpoints(12P+kv_both, WarmR2)",
        "scene": "S53C · gdn_ckpt=1 全12P+B 热缓存 R2（独立 67.48 C · 定位 kv_both 多模态 TPOT 副作用 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.3% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.7 ms",
        "goodput": "综合 81.2 (A) · 均 0.90 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s50d_16die_v036_s50c_mtp1_fair_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, kv_lease=180) + v0.36.0(f9714e961244) + PRESET=s49a_champion + PureMtpOpt(KVOnly+W8A8LMH) + SPECULATIVE_TOKENS=1(MTP=1)",
        "scene": "S50D · PRESET=s49a_champion + PureMtpOpt + 公平 MTP=1（独立 67.59 C · 多模态 97.6% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.7% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 22.3 ms",
        "goodput": "综合 81.1 (A) · 均 0.94 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s50c_16die_v036_s49afull_mtpopt_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, kv_lease=180) + v0.36.0(f9714e961244) + ViT3B[1024,4096,8192]+Decouple + PersistentTextGR(1024/2048) + Auto-SJF + TPOT_DONOR(0.55) + DECODE_MBT=8192 + PureMtpOpt(KVOnly+W8A8LMH)",
        "scene": "S50C · 100% 同配 S49A + 纯 PureMtpOpt (MTP=2)（独立 66.99 C medium · +0.82 分 · 多模态 +11.5pp · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 75.6% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 80.5 (A) · 均 0.92 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s52b_16die_3f26_12p4d_tpotdonor068_25863_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=6, MIN_P=8, MIN_D=4, tpot_donor=0.68, kv_lease=180) + nightly20261228(3f26482b, #28881+#28874+#28910+#27898) + PRESET=s49a_champion + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #27719 + #25863(GDN-Ring16+1)",
        "scene": "S52B · #25863 L3 冒烟 + tpot_donor=0.68 边界消融（独立 67.22 C medium · 锁定 donor=0.55 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 76.1% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.3 ms",
        "goodput": "综合 80.5 (A) · 均 0.93 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s49a_16die_v036_vit3b_pdecouple_c96",
        "hw": "atlas_a3_910c_16die · 12P+4D SWING=6 + v0.36.0 + 3-Bucket ViT CG [1024,4096,8192] + Prefill Decouple + MTP=2 + MBT=8192 + ENGRAM_OFFLOAD=true",
        "scene": "S49A · v0.36.0 + 3桶ViT图 + Prefill解耦 + MTP=2 @ c=96（v0.36.0 起点基座 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 74.5% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.4 ms",
        "goodput": "综合 79.2 (B) · 均 0.89 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s44_16die_12p4d_swing6_c96",
        "hw": "atlas_a3_910c_16die · ",
        "scene": "S44 · 8 卡 16 Die (12P+4D SWING=6 @ c=96 · 综合最稳)",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 74.1% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 20.9 ms",
        "goodput": "综合 79.1 (B) · 均 0.90 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s47_16die_12p4d_o31_swing6_c96",
        "hw": "atlas_a3_910c_16die · 12P+4D Elastic FastTidal(SWING=6) + O31 PREFILL_MTP_ATTN_ONLY + #28171 Persistent TextGR + #28296",
        "scene": "S47 · 真 8 卡 16 Die (12P+4D SWING=6 + O31 @ c=96 · 0错)",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 74.0% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.0 ms",
        "goodput": "综合 79.0 (B) · 均 0.89 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s45_16die_12p4d_swing6_c112",
        "hw": "atlas_a3_910c_16die · ",
        "scene": "S45 · 8 卡 16 Die (12P+4D SWING=6 @ c=112 · 吞吐/能效峰值)",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 69.9% · 0 错",
        "users": "c=112 (7 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 21.4 ms",
        "goodput": "综合 79.0 (B) · 均 0.96 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s48a_16die_569ec6b_autocalib_c96",
        "hw": "atlas_a3_910c_16die · 12P+4D SWING=6 + TextGR 100ms Auto-Calib R* + O31 + MBT=8192 + EC(2GB) + Auto-SJF",
        "scene": "S48A · TextGR 启动自标定 R* (#28171) @ c=96（0 错零退化）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 73.5% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 20.8 ms",
        "goodput": "综合 78.8 (B) · 均 0.91 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s43_16die_10p6d_c96",
        "hw": "atlas_a3_910c_16die · ",
        "scene": "S43 · 8 卡 16 Die (10P+6D SWING=6 @ c=96 · 0错首通)",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 73.4% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 20.8 ms",
        "goodput": "综合 78.1 (B) · 均 0.88 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s46_16die_1227_pr28296_12p4d_c96",
        "hw": "atlas_a3_910c_16die · ",
        "scene": "S46 · 8 卡 16 Die (12-27 镜像 + #28296 @ c=96 · 潮汐 53.3%)",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 73.4% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.7 ms",
        "goodput": "综合 77.7 (B) · 均 0.86 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s48b_16die_cb4d65d_hotspot_c96",
        "hw": "atlas_a3_910c_16die · 12P+4D SWING=6 + fanout=0.25/slack=2 + lane_iso=4096/SLOTS=2 (negative ablation)",
        "scene": "S48B · 激进扇出+双槽泳道隔离消融 @ c=96（反例 -1.08 分 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 72.0% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.1 ms",
        "goodput": "综合 77.3 (B) · 均 0.87 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s49c_16die_v036_engram_npu_c96",
        "hw": "atlas_a3_910c_16die · 12P+4D SWING=6 + v0.36.0 + 3-Bucket ViT CG + ENGRAM_CPU_OFFLOAD=false (64GB HBM ablation)",
        "scene": "S49C · ENGRAM_CPU_OFFLOAD=false 64GB显存墙消融 @ c=96（反例 -1.59 分 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 72.7% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.9 ms",
        "goodput": "综合 76.5 (B) · 均 0.86 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s60a_16die_3f26_w13_zerocopy_swing2_vit5b_pmbt16k_c96",
        "hw": "atlas_a3_910c_16die · 8-Card 16-Die 12P+4D Elastic(SWING=2: 10PureP+2kv_both+4PureD, MIN_P=8, MIN_D=4, tpot_donor=0.55, kv_lease=180) + nightly20261228(3f26482b) + PRESET=s57_champion + PREFILL_MBT=16384 + PureMtpOpt + SPECULATIVE_TOKENS=1(MTP=1) + TextGR-AutoCalib(fa8822f51f) + #25863 + W6-AICore(qsa_meta_triton+bounds+where) + GDNInternalPrefillCheckpoints(pure_p:10_dies) + VFIRST_FALSE=0(HardwareProfile@4359c9f511) + GDN-SortFree-ZeroCopy(ecca139fd5) + ViT-5Bucket(256,512,1024,4096,8192)",
        "scene": "S60A · PREFILL_MBT=16384 倒 U 上界强反例（独立 62.99 C / -6.92 vs 6400 · mixed 59.2% / tidal 38.7% · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 70.2% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 74.9 (B) · 均 0.88 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s48c_16die_mbt16384_c96",
        "hw": "atlas_a3_910c_16die · 12P+4D SWING=6 + PREFILL_MBT=16384 (chunk HOL negative ablation, locks MBT=8192)",
        "scene": "S48C · PREFILL_MBT=16384 分块头阻消融 @ c=96（反例 -4.78 分 · medium · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 67.3% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 22.4 ms",
        "goodput": "综合 71.6 (B) · 均 0.83 QPS/die"
      },
      {
        "load_key": "a3_16die",
        "entry_id": "a3_v21_s49b_16die_v036_vit3b_mtp0_c96",
        "hw": "atlas_a3_910c_16die · 12P+4D SWING=6 + v0.36.0 + 3-Bucket ViT CG + DISABLE_MTP=1 (TPOT95 29.9ms breaches 25ms MM SLA)",
        "scene": "S49B · MTP=0 禁投机 25ms SLA墙消融 @ c=96（反例 -8.51 分 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_16die)",
        "sla": "SLA 达标 66.2% · 0 错",
        "users": "c=96 (6 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 30.4 ms",
        "goodput": "综合 66.2 (C) · 均 0.57 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_h1_repro_5p3d_c64",
        "hw": "nvidia_h800_141g_8die · 5P+3D NixlConnector (clean single-arm cold-start @ c=64)",
        "scene": "H800 · 5P+3D 单臂冷起隔离 MTP=2 @ c=64（Nixl · 峰值 83.38 A · 0 错）",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 88.6% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 8.4 ms",
        "goodput": "综合 84.8 (A) · 均 3.66 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_s1_dp8_c112",
        "hw": "nvidia_h800_141g_8die · ",
        "scene": "DP=8 Stock @ c=112（14 req/die · 最优）",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 82.3% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 38.8 ms",
        "goodput": "综合 80.7 (A) · 均 3.78 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_s4_c64_if",
        "hw": "nvidia_h800_141g_8die_5p3d · ",
        "scene": "5P+3D NixlConnector + Rust SR-BRing @ c=64（PD 最优拐点）",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 84.9% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 9.8 ms",
        "goodput": "综合 80.4 (A) · 均 3.34 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_s4_c96_if",
        "hw": "nvidia_h800_141g_8die_5p3d · ",
        "scene": "5P+3D NixlConnector + Rust SR-BRing @ c=96",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 76.4% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 10.8 ms",
        "goodput": "综合 79.2 (B) · 均 4.12 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_s2_c96_if",
        "hw": "nvidia_h800_141g_8die_5p3d · ",
        "scene": "5P+3D NixlConnector 原生路由（S2）@ c=96",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 76.5% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 11.7 ms",
        "goodput": "综合 78.6 (B) · 均 4.02 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_s2_c64_if",
        "hw": "nvidia_h800_141g_8die_5p3d · ",
        "scene": "5P+3D NixlConnector 原生路由（S2）@ c=64",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 83.5% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 10.1 ms",
        "goodput": "综合 78.5 (B) · 均 3.26 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_s4_c112_if",
        "hw": "nvidia_h800_141g_8die_5p3d · ",
        "scene": "5P+3D NixlConnector + Rust SR-BRing @ c=112",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 73.8% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 12.3 ms",
        "goodput": "综合 78.4 (B) · 均 4.35 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_s1_dp8_c96",
        "hw": "nvidia_h800_141g_8die · ",
        "scene": "DP=8 Stock @ c=96（12 req/die）",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 84.2% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 37.1 ms",
        "goodput": "综合 78.1 (B) · 均 3.29 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_closeout_5p3d_ucg_mtp0_mnbt8k_sjf_c64",
        "hw": "nvidia_h800_141g_8die_5p3d · 5P+3D All-kv_both FULL_DECODE_ONLY + MTP=0 + mnbt=8192 + Rust SR-BRing AUTO_SJF (static, c=64)",
        "scene": "H800 · 5P+3D 封板锚点 MTP=0 + mnbt8192 + AUTO_SJF @ c=64（全 ucg · conf=high · 0 错）",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 85.2% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 12.0 ms",
        "goodput": "综合 76.8 (B) · 均 2.77 QPS/die"
      },
      {
        "load_key": "h800_dp8",
        "entry_id": "h800_v21_s1_dp8_c64",
        "hw": "nvidia_h800_141g_8die · ",
        "scene": "DP=8 Stock @ c=64（8 req/die）",
        "ctx": "32K (CC-Bench v2 · h800_dp8)",
        "sla": "SLA 达标 80.8% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 33.9 ms",
        "goodput": "综合 66.7 (C) · 均 2.12 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s13c_o31_fasttidal44_d24_c112",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "Atlas A5 (8×950DT) · 步 7 稳健冠军（5P+3D + O31 + FastTidal 4/4 d=24 + EC=0 @ c=112 · 单卡吞吐反超 H800）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 79.8% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 11.6 ms",
        "goodput": "综合 86.3 (A) · 均 3.85 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s14c_o31_ft44_d24_c120",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "Atlas A5 (8×950DT) · 步 8 峰值吞吐冠军（O31 + FastTidal 4/4 d=24 + EC=0 @ c=120 · 0 错能效新高）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 78.2% · 0 错",
        "users": "c=120 (15 req/die) · 5400 reqs",
        "utps": "均值 TPOT95 12.4 ms",
        "goodput": "综合 85.5 (A) · 均 3.80 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s6v4_noec_sjf_c112",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 6 · 5P+3D + Opt + Auto-SJF + 关闭 EC CPU 拷贝 + Zipf 0.33（c=112 · 最优）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 79.8% · 0 错",
        "users": "c=112 (14 req/die) · 5040 reqs",
        "utps": "均值 TPOT95 12.0 ms",
        "goodput": "综合 85.5 (A) · 均 3.71 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s6v4_noec_sjf_c96",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 5b · 5P+3D + Opt + Auto-SJF + 关闭 EC CPU 拷贝（c=96 · 潮汐最高分）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 79.8% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 11.2 ms",
        "goodput": "综合 81.9 (A) · 均 3.25 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s5_v5_5p3d_tidal_zipf033_c96",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 5 · 纯 Rust SR-BRing + 闭环自动潮汐 + Zipf 0.33（c=96）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 80.2% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 12.2 ms",
        "goodput": "综合 81.0 (A) · 均 3.22 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s4_5p3d_rust_srbring_c96_v2",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 4 · 全栈纯 Rust SR-BRing 路由（静态 5P+3D）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 71.7% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 11.7 ms",
        "goodput": "综合 73.0 (B) · 均 3.12 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s3_5p3d_opt_rust_stock_c96",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 3 · 算子与框架层优化（阶段一底座 × 5P+3D）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 70.0% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 11.9 ms",
        "goodput": "综合 71.0 (B) · 均 3.00 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s2_5p3d_stock_rust_stock_c96_v2",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 2 · 纯原生 PD 对照：5P+3D（纯 Rust least_tokens）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 72.7% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 12.8 ms",
        "goodput": "综合 70.7 (B) · 均 2.82 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_s1_dp8_stock_c96",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 1 · 原生基线：8 卡共址（DP=8 Stock）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 37.8% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 92.8 ms",
        "goodput": "综合 32.0 (D) · 均 0.61 QPS/die"
      },
      {
        "load_key": "c96",
        "entry_id": "a5_v21_comm_v035rc1_dp8_nongex_c96",
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 0 · 社区官方镜像基线（v0.35.0rc1-a5 DP=8 Stock @ c=96）",
        "ctx": "32K (CC-Bench v2 · c96)",
        "sla": "SLA 达标 36.2% · 0 错",
        "users": "c=96 (12 req/die) · 4320 reqs",
        "utps": "均值 TPOT95 102.9 ms",
        "goodput": "综合 30.7 (D) · 均 0.54 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s26r_s25_satprobe_c48_r2",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 7 · S26r 历史新王（S9 + O31 + #28171 Persistent TextGR 2048/1024 · 双测稳破 A 级）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 74.7% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 21.3 ms",
        "goodput": "综合 84.1 (A) · 均 0.93 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s30_s25_hcpers1024_c48",
        "hw": "atlas_a3_910c_8die · 5P+3D_O31_#28171_pmin1024_c48",
        "scene": "步 7b · S30 首例高置信度 A 级（#28171 Persistent TextGR + O31 · medium 置信度 · 0 错）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 74.2% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 21.4 ms",
        "goodput": "综合 83.6 (A) · 均 0.91 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s37_1227img_qsameta_pr28296_o31_hcpers2048_c48",
        "hw": "atlas_a3_910c_8die · 5P+3D_1227img_surgical_v2_pr28296",
        "scene": "步 8 · A3 12-27 新镜像手术包（#28296 + O28 + #28171 + O31 · 较未开 #28296 +1.38 分 / TPOT -2.9ms）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 74.3% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 22.5 ms",
        "goodput": "综合 81.9 (A) · 均 0.88 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s9_6p2d_tpot_donor_c48",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 6 · Atlas A3 6P+2D + EC + Rust 自动 SJF + TPOT 余量捐赠潮汐（c=48 · 首破 A 级）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 72.8% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 21.9 ms",
        "goodput": "综合 81.7 (A) · 均 0.89 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s5_v5_c48_adaptive_rev",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 5 · 纯 Rust SR-BRing(0.33 + 队列上限溢出) + 阶梯防乒乓潮汐（推荐默认）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 68.8% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 77.0 (B) · 均 0.85 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s4_c48",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 4 · 全栈纯 Rust SR-BRing 路由（静态 5P+3D）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 65.6% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 22.1 ms",
        "goodput": "综合 72.8 (B) · 均 0.82 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s3_c48",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 3 · 算子与框架层优化（阶段一底座 × 5P+3D）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 63.7% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 22.3 ms",
        "goodput": "综合 70.1 (B) · 均 0.81 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s2_c48",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 2 · 纯原生 PD 对照：5P+3D（纯 Rust least_tokens）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 63.8% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 22.7 ms",
        "goodput": "综合 69.4 (C) · 均 0.76 QPS/die"
      },
      {
        "load_key": "a3_c48",
        "entry_id": "a3_v21_s1_c48",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 1 · 原生基线：8 卡共址（DP=8 Stock）",
        "ctx": "32K (CC-Bench v2 · a3_c48)",
        "sla": "SLA 达标 43.8% · 0 错",
        "users": "c=48 (6 req/die) · 2160 reqs",
        "utps": "均值 TPOT95 82.8 ms",
        "goodput": "综合 43.3 (D) · 均 0.31 QPS/die"
      },
      {
        "load_key": "a3_c64",
        "entry_id": "a3_v21_s29_s25stack_c64",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 6 · S29 满载新王（O31 + #28171 Persistent TextGR + MBT=8192 + EC=2GB @ c=64 · medium 置信度）",
        "ctx": "32K (CC-Bench v2 · a3_c64)",
        "sla": "SLA 达标 68.9% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 23.7 ms",
        "goodput": "综合 81.0 (A) · 均 1.02 QPS/die"
      },
      {
        "load_key": "a3_c64",
        "entry_id": "a3_v21_nextgen_1226_5p3d_c64",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 6 · Atlas A3 12-26 新镜像 5P+3D + EC + Rust SR-BRing + Auto-SJF（c=64 · medium）",
        "ctx": "32K (CC-Bench v2 · a3_c64)",
        "sla": "SLA 达标 67.1% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 25.4 ms",
        "goodput": "综合 76.4 (B) · 均 0.90 QPS/die"
      },
      {
        "load_key": "a3_c64",
        "entry_id": "a3_v21_s5_v5_c64_slack5_sustain8",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 5 · 纯 Rust SR-BRing(0.33 + max_slack=5) + 4s防抖三相潮汐（推荐默认）",
        "ctx": "32K (CC-Bench v2 · a3_c64)",
        "sla": "SLA 达标 61.7% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 22.8 ms",
        "goodput": "综合 72.7 (B) · 均 0.93 QPS/die"
      },
      {
        "load_key": "a3_c64",
        "entry_id": "a3_v21_s4_5p3d_rust_srbring_c64",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 4 · 全栈纯 Rust SR-BRing 路由（静态 5P+3D）",
        "ctx": "32K (CC-Bench v2 · a3_c64)",
        "sla": "SLA 达标 60.1% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 24.5 ms",
        "goodput": "综合 69.1 (C) · 均 0.90 QPS/die"
      },
      {
        "load_key": "a3_c64",
        "entry_id": "a3_v21_s3_5p3d_opt_rust_stock_c64",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 3 · 算子与框架层优化（eager 修复版 × 5P+3D）",
        "ctx": "32K (CC-Bench v2 · a3_c64)",
        "sla": "SLA 达标 59.4% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 25.1 ms",
        "goodput": "综合 67.7 (C) · 均 0.87 QPS/die"
      },
      {
        "load_key": "a3_c64",
        "entry_id": "a3_v21_s2_5p3d_stock_rust_stock_c64",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 2 · 纯原生 PD 对照：5P+3D（纯 Rust least_tokens）",
        "ctx": "32K (CC-Bench v2 · a3_c64)",
        "sla": "SLA 达标 57.8% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 26.0 ms",
        "goodput": "综合 64.4 (C) · 均 0.79 QPS/die"
      },
      {
        "load_key": "a3_c64",
        "entry_id": "a3_v21_s1_dp8_stock_c64",
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 1 · 原生基线：8 卡共址（DP=8 Stock）",
        "ctx": "32K (CC-Bench v2 · a3_c64)",
        "sla": "SLA 达标 41.5% · 0 错",
        "users": "c=64 (8 req/die) · 2880 reqs",
        "utps": "均值 TPOT95 89.4 ms",
        "goodput": "综合 42.4 (D) · 均 0.37 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · 5P3D_urma_rs_v6_hol",
        "scene": "Atlas A5 · 5P+3D SR-BRing 高峰饱和（CC-Bench v1.1 c=128）",
        "ctx": "32K (CC-Bench v1.1)",
        "sla": "SLA 达标 47.1% · 0 错",
        "users": "c=128 高峰并发",
        "utps": "TPOT95 12.6 ms",
        "goodput": "15.61 QPS · 1.24M tok/MW"
      },
      {
        "hw": "atlas_a3_910c_8die · 5P3D_a3_rs_apc_abc6",
        "scene": "Atlas A3 · 5P+3D Mooncake 8 卡同源（CC-Bench v1.1 c=64）",
        "ctx": "32K (CC-Bench v1.1)",
        "sla": "SLA 达标 52.5% · 0 错",
        "users": "c=64 高峰并发",
        "utps": "TPOT95 25.1 ms",
        "goodput": "5.46 QPS · 1.81M tok/MW"
      }
    ],
    "slo_zero_timeout": [
      {
        "scene": "Atlas A5 8 卡 c=128 高峰饱和混合流（CC-Bench v1.1）",
        "baseline": "Stock apc+abc6: 10.82 QPS · TTFT95 7272ms",
        "ours": "SR-BRing: 15.61 QPS · TTFT95 1957ms",
        "badge": "+44.3% 达标吞吐 · TTFT95 -73.1% · 1.237M tok/MW"
      },
      {
        "scene": "Atlas A3 8 卡 c=64 共址墙突破（CC-Bench v1.1）",
        "baseline": "DP8 Stock: 0.06 QPS · TPOT95 135.0ms",
        "ours": "5P+3D Mooncake: 5.46 QPS · TPOT95 25.1ms",
        "badge": "91× 达标吞吐 · 能效 1.81M tok/MW (3.41×)"
      },
      {
        "scene": "1M 上下文混压 512K 巨请求（短流抗头阻）",
        "baseline": "无泳道隔离：A3 短流 TTFT P95 58,146 ms（大面积超时）",
        "ours": "动态泳道隔离：A5 短流 931.4 ms（亚秒 0 错），A3 改善 5.43×",
        "badge": "统一开满 1M 窗口且零饿死在线短流"
      }
    ],
    "generations": [
      {
        "dim": "单机基座与跨代统一",
        "v34": "分叉私有补丁、无统一硬件契约",
        "v35_tr": "多分支按芯片硬编码",
        "nextgen": "上游标准 HardwareProfile 单分支 + MRV2 原生 ACLGraph（抓图 4s）",
        "gain": "A3/A5 统一单分支，零私改绕路"
      },
      {
        "dim": "PD 分离与跨卡传输",
        "v34": "DP=8 共址混布（TPOT 50–123ms）",
        "v35_tr": "静态 PD + 传统 RPC 传 KV",
        "nextgen": "5P+3D / 6P+2D URMA 零拷贝 + kv_both 预留弹性位",
        "gain": "A3 91× Stock、A5 TPOT 降约 10× 至 7.5–9ms"
      },
      {
        "dim": "分布式网关调度",
        "v34": "轮询 / 纯最小负载（热点坍塌）",
        "v35_tr": "Stock apc+abc6（饱和头阻）",
        "nextgen": "纯 Rust SR-BRing 路由（512B 守卫 + 在线热点扇出）+ 53ms 零丢包热切",
        "gain": "A5 c=128 +44.3% 达标吞吐、A3 热点 +26.3%~42.0% QPS"
      },
      {
        "dim": "多模态与长上下文",
        "v34": "短窗截断、视觉重复编码",
        "v35_tr": "无泳道隔离（512K 拖垮短流）",
        "nextgen": "统一 1M 窗口 + 泳道隔离 + A3 2 GiB ECCPU / A5 EC=0 视觉策略",
        "gain": "座舱 SLA +14pp，A5 EC=0 净胜 +3.85 pts，短流亚秒 0 错"
      },
      {
        "dim": "评测与防腐化治理",
        "v34": "人工单点脚本、口径漂移",
        "v35_tr": "零散 JSON 与手抄 Markdown",
        "nextgen": "CC-Bench v2 8 子集 3 支柱动态榜 + 10 项 Quality-Guard + 不可变 Manifest",
        "gain": "全链路可溯源、防腐化机械校验"
      }
    ],
    "sizing_guide": [
      {
        "profile": "未知通用混合在线流量（默认推荐）",
        "topo": "Atlas A5 8 卡 · 4P+4D 弹性 URMA (SWING=3, MIN_D=2, d_reqs=36) + MTP=1 + 纯 AI Core + EC=0",
        "ds": "D4",
        "ref": "CC-Bench v2.1 v0.36.0 c=112 S35+S36 6r 75.97 B / S36 76.57 B / S42 Tput&Eff 新高（0 错）"
      },
      {
        "profile": "重 Prefill 突发 / 潮汐相变业务",
        "topo": "Atlas A5 8 卡 · 6P+2D URMA + MTP=1 + 纯 AI Core + SR-BRing + EC=0",
        "ds": "D3",
        "ref": "S40 初始 6P+2D 75.94 B / S47 实证 Tier-3 强依赖 6P+2D Prefill 产能（禁锁 MIN_D=3）"
      },
      {
        "profile": "高性价比主力云推理（Atlas A3 真 8 卡 16 Die）",
        "topo": "Atlas A3 16-Die · 12P+4D 弹性 Mooncake (SWING=2 + PREFILL_MBT=6400 + ViT-5B) + MTP=1 + pure_p gdn_ckpt + 2 GiB ECCPU",
        "ds": "D2",
        "ref": "CC-Bench v2.1 c=96 S61A 69.91 C med #1! / S58C+S59A 6r 69.58 C / S59B 69.33 C high（跨机型总榜 70.98 B · 0 错）"
      },
      {
        "profile": "长文 RAG / 多模态视觉 / 重 Decode 业务",
        "topo": "Atlas A5 8 卡 · 4P+4D / 5P+3D URMA + 3 桶 ViT ACLGraph + EC=0（A5 实证关 EC +3.85 pts）",
        "ds": "D1",
        "ref": "A5 多模态 97.8 S（+44.6% vs H800 5P+3D）· RAG 99.8 S（+24.4% vs H800）"
      },
      {
        "profile": "智能座舱 1M 混跑与零幻觉车控",
        "topo": "双代昇腾 1M 泳道隔离 + 极速直出/降级双轨（A3 开 2 GiB ECCPU / A5 关 EC=0）",
        "ds": "D6",
        "ref": "200/200 FC 零幻觉、A5 短流 931ms 亚秒"
      }
    ]
  },
  "cockpit": {
    "pitfalls": [
      {
        "idx": "1",
        "title": "前缀卫生体检与对称热点扇出",
        "detail": "将动态车速/经纬度/时间戳移至提示词尾部（多模态严守“共用文本在前、动态图片在后”），防止共享前缀缓存归零并避免全车队打爆单卡。"
      },
      {
        "idx": "2",
        "title": "统一 1M 窗口与短长泳道隔离",
        "detail": "放开原生 1M 上下文并在网关层隔离 512K 行车复盘与高频短车控，消除巨请求队头阻塞。"
      },
      {
        "idx": "3",
        "title": "车控工具调用“极速直出 + 零漏调自动降级”",
        "detail": "杜绝盲目关闭思考导致的“口头说已打开、实际未调接口”假执行幻觉，兼得低时延与 100% 零幻觉。"
      },
      {
        "idx": "4",
        "title": "车队分级选型标尺",
        "detail": "同步验证 35B 混合快轨与 552B/744B 旗舰模型，确立“35B 快轨扛 90% 高频多模态交互、旗舰承接重型规划”的成本最优架构。"
      }
    ],
    "tech_probes": [
      {
        "id": "Auto-T1",
        "subsystem": "前缀卫生与双端 APC 亲和",
        "method": "动态车况置头 vs 置尾 + 对称扇出对照",
        "guides": "根治车队共享工具定义缓存洗零（TTFT95 降 6.76×）"
      },
      {
        "id": "Auto-T2",
        "subsystem": "4–6 路 720P 视觉编码并发",
        "method": "真实无损 PNG 帧 + ECCPU 缓存命中压测",
        "guides": "标定座舱亚秒首字与视觉缓存收益边界"
      },
      {
        "id": "Auto-T3",
        "subsystem": "1M 上下文泳道隔离防头阻",
        "method": "32 路短车控同池注入 512K 整日行车复盘",
        "guides": "验证短流 TTFT95 亚秒零超时与长流零受损"
      },
      {
        "id": "Auto-T4",
        "subsystem": "车控 Function Calling 零幻觉",
        "method": "200 题标准车控规范：盲关思考 vs 极速直出+降级",
        "guides": "杜绝口头承诺未调接口的假执行幻觉"
      },
      {
        "id": "Auto-T5",
        "subsystem": "双代昇腾单卡与 16 卡弹性",
        "method": "35B 快轨 + 552B/744B 旗舰分级选型与热切",
        "guides": "确定 90% 高频快轨 + 10% 复杂规划配比"
      }
    ],
    "commercial_exams": [
      {
        "id": "Auto-B1",
        "scenario": "全真车队高频语音车控",
        "mix": "短指令 + 固定车控工具集高复用并发",
        "sla": "TTFT P95 ≤ 350ms · FC 100% 零漏调"
      },
      {
        "id": "Auto-B2",
        "scenario": "多路环视视觉问答",
        "mix": "真实无损 PNG 帧 + 动态车况置尾混跑",
        "sla": "TTFT P95 ≤ 1.0s · TPOT ≤ 25ms"
      },
      {
        "id": "Auto-B3",
        "scenario": "统一 1M 窗车书/行车复盘混跑",
        "mix": "短车控流 + 512K 巨请求同池并发",
        "sla": "短流亚秒无饿死 · 全程 0 报错"
      }
    ],
    "dual_gen_proofs": [
      {
        "dim": "前缀卫生（动态车况置尾）",
        "a3": "TTFT P95 638 → 220 ms",
        "a5": "TTFT P95 1,753 → 259 ms (6.76×)",
        "insight": "消除动态前缀污染后，双代共享前缀复用瞬间释放"
      },
      {
        "dim": "1M 窗混压 512K 抗头阻",
        "a3": "短流 P95 58.1s → 10.7s (5.43×)",
        "a5": "短流 P95 931.4 ms（亚秒 0 错）",
        "insight": "泳道隔离守住在线短流红线，A5 压进亚秒级"
      },
      {
        "dim": "200 题车控 FC 零幻觉",
        "a3": "200/200 (100.0%, 0 幻觉)",
        "a5": "200/200 (100.0%, 0 幻觉)",
        "insight": "极速直出 + 零漏调降级较纯思考档降延 55%"
      },
      {
        "dim": "全量 MME 无损精度",
        "a3": "稳守 2186.2 ± 2σ 无损带",
        "a5": "6 臂 14,244 题法医审计无损",
        "insight": "主动物理删除掉点标量开关，绝不拿精度换速度"
      },
      {
        "dim": "5P+3D PD 分离商业综合",
        "a3": "5.46 QPS (91× Stock · 1.81M/MW)",
        "a5": "15.61 QPS (+44.3% V6 · 1.24M/MW)",
        "insight": "PD 分离破共址墙，双代单分支 HardwareProfile 统一"
      },
      {
        "dim": "跨机全真车队混合并发",
        "a3": "CC-Bench v2.1 16-Die S61A 69.91 C med #1! (all_hw 70.98 B, MBT=6400+ViT-5B+SWING=2) / S59B 首解全 8 conf=high (0 错)",
        "a5": "CC-Bench v2.1 v0.36.0 S35+S36 6r 75.97 B / S36 76.57 B / S42 AI Core 76.13 B / S51+S52 16 重绑 0×502 (0 错)",
        "insight": "双代昇腾同考卷 0 错封榜，A5 多模态/RAG 反超 H800 5P+3D，A3 首解全 8 conf=high"
      }
    ]
  }
};
