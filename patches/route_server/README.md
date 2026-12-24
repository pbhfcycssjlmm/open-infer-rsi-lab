# InferTurbo/RouteServer Production Patch Series (`SR-BRing V5` + Graceful Drain + Autonomous Tidal Controller)

Three clean, orthogonal, Apache-2.0 patches built against `InferTurbo/RouteServer@72c8af5` (`v0.2.0`) and verified with `go test -race` plus real 8-die, 16-die, and 32-die cross-node `DEVICE_URMA` production traffic on Ascend 950DT.

## Patch Inventory

| Patch | Scope | Target `RouteServer` Modules | Key Verification |
| :--- | :--- | :--- | :--- |
| **`0001-feat-sr-bring-v4-zero-knob-scheduler.patch`** | Role-asymmetric bounded-load prefix-affinity scheduler (`sr-bring`) + zero-knob online sliding-window concentration auto-fanout (with hysteresis arm/disarm) | `pkg/route-server/scheduler/{sr_bring.go,sr_bring_test.go,registration.go}`, `pkg/route-server/handler/pipeline/schedule_phases.go` | `go test -race ./pkg/route-server/scheduler/...` PASS; 16-die cross-node `8P+8D` `DEVICE_URMA` 3-phase regime shift (`3,840/3,840`, 0 err): Zipf `3.29×` QPS (`119.35 vs 36.24`), steady TTFT95 `11.21×` faster (`1,021 vs 11,455ms`), cockpit auto-fanout `136.01 QPS` (`819.8ms` steady95, `1.03×` D-Skew), snapback `76.55 QPS` (`97.03%` P-Hit, `1.00×` `[32×8]`) |
| **`0002-feat-two-phase-quiesce-drain-rebind-role.patch`** | `POST /cluster/instance/rebind-role` in-place `P↔D` role rebind for `kv_both` workers (companion to `vllm-project/vllm-ascend#28075`), preserving `Available` status + Two-Phase Graceful Quiesce-Drain-Rebind (`drain_timeout_ms`) | `pkg/common/{utils/urls.go,cluster/rebind_role.go}`, `pkg/route-server/cluster/singleton/{rebind_role.go,rebind_role_test.go,rebind_drain_test.go}`, `pkg/route-server/instances/rebind_role.go`, `cmd/route_server/server/{server.go,cluster_server.go}` | `go test -race ./pkg/route-server/cluster/singleton/...` PASS; 8-die `3P+2B+3D` 48s nonstop tidal stream 3-arm ablation (`3,345` reqs): Arm 3 graceful drain (`391–393ms` `P→D`, `1,737–1,839ms` `D→P` under `96` in-flight decodes) achieves `0/1,199` drops (`+13.1%` aggregate QPS, `+20.8%` P3 QPS) and cuts P2/P3 Max TTFT by `70%–75%` vs immediate rebind (`drain=0`) |
| **`0003-feat-closed-loop-tidal-auto-rebind-controller.patch`** | Opt-in (default OFF) closed-loop autonomous tidal `P↔D` rebind controller (`RS_TIDAL_REBIND_CONFIG` / `POST /cluster/tidal-rebind/config` / `GET /cluster/tidal-rebind/status`) with persistence-window hysteresis, per-instance cooldown, hard `min_prefill`/`min_decode` floors, bounded parallel drain, and direct delegation to Two-Phase Graceful Drain | `pkg/route-server/cluster/singleton/{tidal_controller.go,tidal_controller_test.go}`, `pkg/common/utils/urls.go`, `cmd/route_server/server/{server.go,cluster_server.go}` | `go test -race` `11/11` PASS; live 8-die `3P+2B+3D` 60s nonstop unattended tidal wave (`1,673/1,673`, `0` err): zero manual rebind calls, autonomous `2× P→D` (`6ms, rem=0`) + `2× D→P` (`5ms/52ms, rem=0`), instant P3 snapback (`17.8 QPS`, `TTFT95=1,713.54ms`, `TPOT95=11.18ms`) |

## Apply & Verify

```bash
git clone https://gitcode.com/InferTurbo/RouteServer.git && cd RouteServer
git checkout 72c8af5
git apply /path/to/0001-feat-sr-bring-v4-zero-knob-scheduler.patch
git apply /path/to/0002-feat-two-phase-quiesce-drain-rebind-role.patch
git apply /path/to/0003-feat-closed-loop-tidal-auto-rebind-controller.patch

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

## Prior-Art & Attribution

- Extends `InferTurbo/RouteServer` (Apache-2.0) scheduler plugin interface (`pkg/route-server/scheduler`) and `SingletonClusterService` / `InstanceManager` administration endpoints.
- Complements `vllm-project/vllm-ascend#28075` (`DualRoleMemfabricBackend` for bidirectional `kv_role=kv_both` on MemFabric `DEVICE_URMA`) and `vllm-project/vllm-ascend#27719` (`MooncakeConnectorV2` `kv_both`).
