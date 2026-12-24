# InferTurbo/RouteServer Production Patch Series (`SR-BRing V5` + Graceful Drain + Autonomous Tidal Controller)

Three clean, orthogonal, Apache-2.0 patches built against `InferTurbo/RouteServer@72c8af5` (`v0.2.0`) and verified with `go test -race` plus real 8-die, 16-die, and 32-die cross-node `DEVICE_URMA` production traffic on Ascend 950DT.

## Patch Inventory

| Patch | Scope | Target `RouteServer` Modules | Key Verification |
| :--- | :--- | :--- | :--- |
| **`0001-feat-sr-bring-v4-zero-knob-scheduler.patch`** | Role-asymmetric bounded-load prefix-affinity scheduler (`sr-bring`) + zero-knob online sliding-window concentration auto-fanout (with hysteresis arm/disarm) | `pkg/route-server/scheduler/{sr_bring.go,sr_bring_test.go,registration.go}`, `pkg/route-server/handler/pipeline/schedule_phases.go` | `go test -race ./pkg/route-server/scheduler/...` PASS; **16-die (`8P+8D`)**: Zipf `3.29×` QPS (`119.35 vs 36.24`), steady TTFT95 `11.21×` faster (`1,021 vs 11,455ms`), cockpit `136.01 QPS` (`819.8ms` steady95, `1.03×` D-Skew), snapback `76.55 QPS` (`97.03%` P-Hit); **32-die 4-node (`16P+16D DEVICE_URMA`, `2,560/2,560`, 0 err)**: Zipf-64 `c=256` **`10.96×` QPS** (`176.00 vs 16.06`), TTFT95 **`16.31×` lower** (`1,712.4 vs 27,925.8ms`, steady `14.04×` lower `1,617.2 vs 22,703.6ms`), cockpit `c=256` **`1.95×` QPS** (`222.09 vs 114.15`, steady TTFT95 `2.33×` lower `1,111.5 vs 2,591.3ms`), snapback `c=128` `+29.6%` QPS (`139.84 vs 107.89`) |
| **`0002-feat-two-phase-quiesce-drain-rebind-role.patch`** | `POST /cluster/instance/rebind-role` in-place `P↔D` role rebind for `kv_both` workers (companion to `vllm-project/vllm-ascend#28075`), preserving `Available` status + Two-Phase Graceful Quiesce-Drain-Rebind (`drain_timeout_ms`) | `pkg/common/{utils/urls.go,cluster/rebind_role.go}`, `pkg/route-server/cluster/singleton/{rebind_role.go,rebind_role_test.go,rebind_drain_test.go}`, `pkg/route-server/instances/rebind_role.go`, `cmd/route_server/server/{server.go,cluster_server.go}` | `go test -race ./pkg/route-server/cluster/singleton/...` PASS; 8-die `3P+2B+3D` 48s nonstop tidal stream 3-arm ablation (`3,345` reqs): Arm 3 graceful drain (`391–393ms` `P→D`, `1,737–1,839ms` `D→P` under `96` in-flight decodes) achieves `0/1,199` drops (`+13.1%` aggregate QPS, `+20.8%` P3 QPS) and cuts P2/P3 Max TTFT by `70%–75%` vs immediate rebind (`drain=0`) |
| **`0003-feat-closed-loop-tidal-auto-rebind-controller.patch`** | Opt-in (default OFF) closed-loop autonomous tidal `P↔D` rebind controller (`RS_TIDAL_REBIND_CONFIG` / `POST /cluster/tidal-rebind/config` / `GET /cluster/tidal-rebind/status`) with persistence-window hysteresis, per-instance cooldown, hard `min_prefill`/`min_decode` floors, bounded parallel drain, and direct delegation to Two-Phase Graceful Drain | `pkg/route-server/cluster/singleton/{tidal_controller.go,tidal_controller_test.go}`, `pkg/common/utils/urls.go`, `cmd/route_server/server/{server.go,cluster_server.go}` | `go test -race` `11/11` PASS; live 8-die `3P+2B+3D` 60s nonstop unattended tidal wave (`1,673/1,673`, `0` err): zero manual rebind calls, autonomous `2× P→D` (`6ms, rem=0`) + `2× D→P` (`5ms/52ms, rem=0`), instant P3 snapback (`17.8 QPS`, `TTFT95=1,713.54ms`, `TPOT95=11.18ms`) |
| **`0004-feat-sr-bring-v6-token-slack-and-soft-express-lane.patch`** | Opt-in (default OFF) `SR-BRing V6`: token-bounded home/shadow slack (`max-token-slack`) + work-conserving length-aware soft express-lane HoL isolation (`short-prompt-max-load`, `express-lane-ratio`, `express-overflow-load`) with automatic express-lane shared-prefix fanout | `pkg/route-server/scheduler/{sr_bring.go,sr_bring_test.go}` | `go test -race` `6/6` PASS; live 8-die Atlas A5 `CC-Bench v1` (`5P+3D`, `0` err, same-session A/B vs V5): `c=32` **`15.14 vs 11.28 QPS` (`+34.2%`, `95.6%` SLA, `TTFT95 957 vs 2,424ms`, `A=100% B=88% C=98% D=100%`, `645.8K tok/MW`)**, `c=64` **`21.46 vs 20.47 QPS` (`83.3%` SLA, `TTFT95 980ms`, `1.047M tok/MW`)**, `c=128` **`27.09 vs 24.16 QPS` (`+12.1%`, `71.2%` SLA, `TTFT95 1,242ms`, `TPOT95 12.8ms`, `1.480M tok/MW`, `2.12×` vs `apc+abc6`)** |

## Apply & Verify

```bash
git clone https://gitcode.com/InferTurbo/RouteServer.git && cd RouteServer
git checkout 72c8af5
git apply /path/to/0001-feat-sr-bring-v4-zero-knob-scheduler.patch
git apply /path/to/0002-feat-two-phase-quiesce-drain-rebind-role.patch
git apply /path/to/0003-feat-closed-loop-tidal-auto-rebind-controller.patch
git apply /path/to/0004-feat-sr-bring-v6-token-slack-and-soft-express-lane.patch

go test -race -v ./pkg/route-server/scheduler/... -run "TestSRBRing|TestSrBring"
go test -race -v ./pkg/route-server/cluster/singleton/... -run "TestSingletonHandleRebindInstanceRole|TestGracefulDrainRebindParallelAndSafety|TestTidalController"
go build -o bin/route-server ./cmd/route_server/
go build -o bin/rs-config-tool ./cmd/config-tool/
```

## Example `POST /cluster/instance/rebind-role` (Two-Phase Graceful Drain)

```bash
curl -s -X POST http://127.0.0.1:22987/cluster/instance/rebind-role \
  -H "Content-Type: application/json" \
  -d '{
    "instance_name": "b0",
    "ip": "127.0.0.1",
    "port": 22603,
    "from_role": "decode",
    "to_role": "prefill",
    "drain_timeout_ms": 15000
  }'
# Response: {"drained_ms":1839,"remaining_inflight":0,"result":"accepted","timed_out":false}
```

## Prebuilt Release & Cross-Vendor Deployment Notes

- **Prebuilt `linux/amd64` static binaries (`route-server` + `rs-config-tool`)**: available on GitHub Releases (`routeserver-v5-preview`).
- **Co-located Multi-Engine Metrics (`127.0.0.1` multi-port)**: always set `collect_from_uniq_ip: false` in `metrics_config_vllm_0.11.0.yaml` so RouteServer scrapes every port on a shared host IP instead of deduplicating to a single endpoint.
- **NVIDIA CUDA (`NixlConnector`) vs Ascend (`MooncakeConnectorV2`)**:
  - **Cross-vendor H800 141GB (`2P+2D`, `Qwen4-35B-A3B-FP8`, real NVLink `NixlConnector`, `0` errors) proof**:
    - Under `--enforce-eager`: `sr-bring` vs `apc+abc6` delivers **`+36.0%` QPS** (`20.76 vs 15.26`), **`+32.9%` tok/MW**, **`-48.4%` TTFT P95** (`1,619 vs 3,140ms`), **`-38.6%` TPOT P95**, and `3.5ms` zero-drop `d1` conditional leave.
    - With Decode **`FULL_DECODE_ONLY` CUDA Graph** (`P` eager + `D` CG): Decode CG **doubles** QPS (`20.76 → 43.33, +108.7%`) and **amplifies** `sr-bring` gain over `apc+abc6` to **`+71.4%` QPS** (`43.33 vs 25.28`), **`+63.0%` tok/MW** (`440.5K vs 270.2K`), **`-63.1%` TTFT P95** (`1,486 vs 4,023ms`), **`-25.1%` TPOT P95** (`57.4 vs 76.7ms`), Cockpit 4K `TTFT P95 -17.4% / TPOT P95 -24.0%`, and **`0.9ms` zero-drop `d1` conditional leave**.
  - **Both** upstream vLLM `NixlConnector` (NVIDIA CUDA) and `MooncakeConnectorV2` (Ascend) require `- vllm_ascend_prepare_request` right after `- prefill_prepare_request` in `deploy/pipelines/pd_separate.yaml` so RouteServer injects standard vLLM `kv_transfer_params: {"do_remote_decode": true, "do_remote_prefill": false, ...}` (otherwise Prefill omits `kv_transfer_params` and streaming requests fail with `kv transfer params is null`). Keep `error_phase: type: default_fail` on NVIDIA CUDA and `type: vllm_ascend_fail` on Ascend.
  - NVIDIA CUDA `NixlConnector` also needs unique `VLLM_NIXL_SIDE_CHANNEL_PORT` per co-located engine, `--shm-size=16g`, `UCX_TLS=self,cuda_copy,cuda_ipc,tcp` (excluding UCX `mm` transport to avoid container mpool segfaults), `UCX_RCACHE_MAX_UNRELEASED=1024`, and for hybrid Mamba/GDN models (e.g., Qwen4-35B-A3B): `VLLM_SSM_CONV_STATE_LAYOUT=DS` plus `--engram-config '{"cpu_offload":false,"dp_shared_memory":false}'` (reduces host shmem from `~40 GiB` to `~3 GiB` per engine on H800 141GB).
- **Conditional Leave Schema (`POST /cluster/instance/leave/conditional`)**: requires `{"instance_names": ["d5"], "expected_routes": {"d5": {"ip": "<host>", "port": 22557, "role": "decode"}}}`.

## Prior-Art & Attribution

- Extends `InferTurbo/RouteServer` (Apache-2.0) scheduler plugin interface (`pkg/route-server/scheduler`) and `SingletonClusterService` / `InstanceManager` administration endpoints.
- Complements `vllm-project/vllm-ascend#28075` (`DualRoleMemfabricBackend` for bidirectional `kv_role=kv_both` on MemFabric `DEVICE_URMA`) and `vllm-project/vllm-ascend#27719` (`MooncakeConnectorV2` `kv_both`).
