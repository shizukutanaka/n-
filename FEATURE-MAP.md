# nmesh 機能地図（FEATURE-MAP）

作成日: 2026-12-14。基準コミット: `08a6353442348ae7847c9b1c5c270a83d7a0b061`。
この地図は、曖昧な「あの機能」から実装・再現入口へ辿るための索引である。数値は現行コード、
`nmesh --help`、読み取り専用の CLI 実行、またはテスト用 fixture から採取した。実機推論を伴う
値でこのレーンで再測できなかったものは「未確認」と書く。

nmesh は CLI + loopback HTTP ゲートウェイの製品なので、「UI での到達方法」は CLI コマンド、
HTTP パス、または同梱 Web UI の要素 id に読み替える。Python パッケージ内部のモジュールは
公開 API ではなく、表では実装へ辿るための識別子として扱う。

## 1. 機能一覧

### 1.1 CLI・インストール・運用機能

| 機能 | 到達方法 | 識別子 | 備考 |
|---|---|---|---|
| インストール | `curl .../install.sh \| bash`、Windows は `install.ps1` | `install.sh`, `install.ps1`, `NMESH_VENV`, `NMESH_REPO` | 専用 venv に `nmesh[gateway,download]` を入れる。POSIX 既定は `$HOME/.nmesh/venv`、Windows 既定は `%USERPROFILE%\.nmesh\venv` |
| バージョン・全体オプション | `nmesh --version`、`nmesh --json`、`nmesh --dry-run` | `main`, `--version`, `--json`, `--dry-run` | 実測出力: `nmesh 0.1.0 (bench=bench-v2, probe_rules=v2:d29cef71d732c50d)`。global `--dry-run` が意味を持つのは `up` |
| ハードウェア検出 | `nmesh doctor [--json] [--profile FILE]` | `doctor`, `_doctor`, `detect_hardware`, `HardwareProfile` | OS/CPU/RAM/GPU/tier/backend/flag/free budget を表示。`--profile` は計画シミュレーション用で実機計測ではない |
| モデルカタログ表示 | `nmesh models [--role ROLE] [--json]` | `models`, `_models`, `load_catalog`, `ModelSpec` | bundled catalog は実測 34 件。role は `chat,code,embed,math,rerank,tool` を確認 |
| ユーザー catalog 上書き | `$NMESH_HOME/models.yaml` | `models.yaml`, `load_catalog` | bundled catalog と同形式。同じ `id` はユーザー定義が優先される |
| 配置計画 | `nmesh plan [--explain] [--roles ...] [--budget total\|free] [--profile FILE]` | `plan`, `_plan`, `_make_plan`, `build_plan`, `Policy`, `Plan` | 実機計画では `plan.json` を保存する。`--profile` の simulated plan は保存しない。既定 roles は `chat,code,embed` |
| 計画適用・起動 | `nmesh up [--detach] [--dry-run] [--no-download] [--port N]` | `up`, `_runtime`, `runtime_up`, `ensure_running` | 欠けた llama.cpp engine / GGUF を取得しうる。`--no-download` で取得を抑止。起動後は gateway を使える |
| gateway 単体起動 | `nmesh serve --port 18000` | `serve`, `_launch_gateway`, `nmesh.gateway.server` | backend が既に動いている場合に foreground gateway だけを起動する |
| 状態表示 | `nmesh status [--json] [--port N]` | `status`, `runtime_status`, `RuntimeStatus` | PID liveness、failed/idle/sleeping、telemetry、job 件数を表示。状態は `state.json` と gateway の双方から合成する |
| 停止 | `nmesh down [--json] [--port N]` | `down`, `runtime_down`, `stop_gateway` | nmesh 管理の service と gateway を止める。外部プロセスや共有 daemon の扱いは supervisor 側で慎重に分岐する |
| plan 再読込 | `nmesh reload [--port N]` | `reload`, `_reload`, `/admin/reload` | 起動中 gateway に最新 `plan.json` を即時適用させる。watchdog も定期検出する |
| service unload | `nmesh unload [SERVICE] [--port N]` | `unload`, `_unload`, `/admin/unload`, `/admin/unload/{service}` | メモリ解放のため engine を停止。次の要求時に自動復帰する |
| ローカル Web UI を開く | `nmesh ui [--port N] [--no-open]` | `ui`, `_ui`, `/ui` | ブラウザで `http://127.0.0.1:<port>/ui` を開く。`--no-open` は URL 表示のみ |
| 接続情報の表示 | `nmesh connect [pasture\|rekai\|sdk] [--port N]` | `connect`, `_connect`, `_CONNECT_APPS` | base URL、model ID、API key 要否、Pasture/RekAI/SDK 向け設定を表示するだけで設定ファイルは書かない |
| 1 回だけ推論 | `nmesh run "prompt" [--role chat] [--stream] [--json]` | `run`, `_run_prompt` | 起動中 gateway に chat request を送る。model は `nmesh-<role>`、既定 role は `chat` |
| job 一覧・取消し | `nmesh jobs [--limit N]`、`nmesh jobs --cancel JOB_ID` | `jobs`, `_jobs`, `JobRegistry` | queued/running/recent job を表示。cancel できるのは queued job のみ |
| runtime log 参照 | `nmesh logs [SERVICE] [--lines N]` | `logs`, `_logs`, `log_path`, `tail_log` | `$NMESH_HOME/logs/<service>.log` を読む。CLI 既定 50 行 |
| 実測ベンチ | `nmesh bench [--service chat] [--tokens 128] [--runs 3] [--passes 2]` | `bench`, `_bench`, `measure`, `measure_controlled` | decode/prefill/TTFT を実測し、安定時だけ `bench.json` に保存。embed-only service は decode bench 対象外 |
| embedding/retrieval 実測 | `nmesh bench --service <embed-service> --retrieval` | `--retrieval`, `measure_embedding`, `measure_retrieval`, `measure_retrieval_chunk_arm` | retrieval ladder と chunk remedy を測る。README 記載の負荷は 432 ladder requests + 約 72 chunk-arm requests |
| 決定的マイクロ評価 | `nmesh eval [--suite core\|extended\|hard] [--depth N] [--categories ...]` | `eval`, `_eval`, `eval_run`, `SUITES`, `suite_digest` | core 16、extended 104、hard 130 task。suite/grader digest が違う記録は比較しない |
| 証拠 inventory | `nmesh evidence [--json]` | `evidence`, `_evidence`, `collect_evidence` | bench/eval/depth 記録、失効理由、再測コマンドを一覧する |
| delegation 測定 | `nmesh orchestrate measure [--suite hard] [--lead chat] [--worker worker]` | `orchestrate measure`, `_orchestrate_measure_command`, `orchestrate_measure` | lead 単独と worker 委譲を A/B 測定し `delegation.json` に保存。実サービスまたは `--lead-url`/`--worker-url` が必要 |
| delegation 証拠表示 | `nmesh orchestrate show [--json]` | `orchestrate show`, `_orchestrate_show`, `load_delegation_cache` | gate decision と cost reasoning を表示。`nmesh-delegate` は allow のときだけ公開される |
| speculative decoding 測定 | `nmesh spec measure --kind ngram\|draft [--repeats 3] [--n-max 3]` | `spec measure`, `_spec_measure_command`, `run_arm`, `engine_identity` | 出力同一性と速度を測り `spec.json` に保存。draft は `--draft` が必要 |
| speculative decoding 証拠表示 | `nmesh spec show [--json]` | `spec show`, `_spec_show`, `load_spec_cache` | target/kind/engine/control/epoch/decision を表示。証拠がなければ plan は speculation を出さない |
| launch 引数 autotune | `nmesh autotune [--json]` | `autotune`, `_autotune` | 実行中 service で context × GPU-layer の小 grid を測り、勝った launch 引数を保存済み plan に書き戻す |
| llama.cpp engine 一覧 | `nmesh engine list [--available] [--json]` | `engine list`, `engine_runtime.installed`, `engine_runtime.build_tags` | installed/active build を表示。`--available` は upstream tag も見る |
| llama.cpp engine 取得 | `nmesh engine install [llamacpp] [--version TAG] [--variant auto]` | `engine install`, `select_asset`, `EngineAsset` | OS/accelerator に合う release asset を `$NMESH_HOME/engines/llamacpp` に入れる |
| engine 切替 | `nmesh engine use TAG` | `engine use`, `engine_runtime.active` | installed build の active を切り替える |
| engine 削除 | `nmesh engine remove TAG` | `engine remove` | installed build を削除する。計画中モデル削除ではない |
| 常駐化 unit 生成・導入 | `nmesh autostart [--install] [--port N]` | `autostart`, `service_unit`, `launcher_script`, `gateway.env` | systemd/launchd/Task Scheduler 向け定義と launcher を作る。`--install` 時だけ書き込む |
| 外部情報 watch | `nmesh watch [--sources zenn,qiita,github,arxiv,hf,x] [--limit 20]` | `watch`, `_watch`, `extract_mentions`, `verify`, `WatchState` | 外部記事・release・HF card から flag/model 候補を抽出するが自動適用しない。`--write-drafts DIR` は catalog-gap draft を書く |
| watch 定期実行 unit | `nmesh watch --unit [--interval-hours 24]` | `--unit`, `watch_unit` | systemd timer/launchd/Task Scheduler 用の定期実行定義を表示する |
| ローカル GGUF 一覧 | `nmesh models local [--json]` | `models local`, `gguf_info`, `parse_label` | `$NMESH_HOME/models` 配下の GGUF、quant、label mismatch、planned 状態を表示 |
| モデル inventory scan | `nmesh models scan [--root DIR] [--json]` | `models scan`, `_models_scan`, `default_stores`, `scan_inventory` | nmesh/Ollama/LM Studio/Hugging Face cache を走査し、重複と variant を集計。`NMESH_MODEL_ROOTS` でも root を足せる |
| ローカル GGUF 削除 | `nmesh models rm NAME [--force]` | `models rm`, `managed_root` | `$NMESH_HOME/models` 内の `.gguf` のみ削除できる。plan 使用中は `--force` が必要 |
| real-backend E2E | `python scripts/e2e.py` | `scripts/e2e.py`, `main`, `NMESH_E2E_MODEL` | 実 llama.cpp + 実 GGUF 前提の統合 harness。前提不足では exit `77` |

### 1.2 Gateway HTTP API

既定 base は `http://127.0.0.1:18000`。gateway は loopback にだけ bind する。現行コードでは
23 個の一意な path、24 個の method+path route を確認した。`NMESH_API_KEY` 設定時は
`/v1/`, `/infill`, `/metrics`, `/admin/`, `/logs`, `/status`, `/ui/api/` が Bearer 認証対象。
`/health` と `/ui` の静的 shell は認証なしだが、UI の status data は `/ui/api/overview` 経由で保護される。

| 機能 | 到達方法 | 識別子 | 備考 |
|---|---|---|---|
| readiness probe | `GET /health` | `health` | `{"status":"ok"}`。認証なし |
| runtime snapshot | `GET /status` | `status_endpoint`, `runtime_status` | supervisor の live runtime snapshot |
| model 一覧 | `GET /v1/models` | `models` | `nmesh-auto`、各 `nmesh-<service>`、gate 許可時は `nmesh-delegate` |
| model 個別情報 | `GET /v1/models/{model_id}` | `model` | 未知 ID は 404 |
| plan 即時 reload | `POST /admin/reload` | `reload_endpoint`, `force_reload` | plan が無ければ 503 |
| 全 service unload | `POST /admin/unload` | `unload_all`, `unload_guarded` | in-flight request がある service は止めない |
| 個別 service unload | `POST /admin/unload/{service}` | `unload_one` | 未知 service は 404 |
| running/idle 状態 | `GET /admin/running` | `running`, `_running_services` | `keep_alive`、running/idle/in_flight を返す |
| Web UI shell | `GET /ui` | `ui_page`, `INDEX_HTML`, `UI_HEADERS` | self-contained HTML。CSP 等の header 付き。5 秒ごとに overview を再読込 |
| Web UI JSON | `GET /ui/api/overview` | `ui_overview`, `build_overview` | plan/runtime/telemetry を 1 payload に合成 |
| telemetry JSON | `GET /metrics` | `metrics`, `telemetry_summary` | service telemetry、concurrency、token calibration |
| Prometheus metrics | `GET /metrics/prometheus` | `metrics_prometheus`, `_prometheus_text` | Prometheus 0.0.4 text。推定値は `approximate` label で区別 |
| service log | `GET /logs/{service:path}?lines=N` | `logs`, `tail_log` | `lines` は 1..1000 に clamp。unsafe/unknown log は 404 |
| job 一覧 | `GET /v1/jobs?limit=N` | `list_jobs`, `JobRegistry`, `list` | 既定 limit 50。active が先、finished が新しい順 |
| job 個別取得 | `GET /v1/jobs/{job_id}` | `get_job` | 未知 ID は 404。backend が進捗を出せば `progress` を含む |
| job 取消し/削除 | `DELETE /v1/jobs/{job_id}` | `cancel_job` | queued は cancel、finished は削除、running は中断できず 409 |
| OpenAI chat | `POST /v1/chat/completions` | `chat_completions`, `proxy` | streaming、role routing、slot limit、swap ordering、telemetry の中心入口 |
| OpenAI legacy completion | `POST /v1/completions` | `legacy_completions` | `prompt` は string/list を受ける。chat と同じ routing 系を通る |
| Anthropic Messages | `POST /v1/messages` | `anthropic_messages` | backend が対応する場合に透過。streaming SSE frame を保持 |
| OpenAI Responses | `POST /v1/responses` | `responses`, `_RESPONSES_BACKENDS` | `llamacpp`, `vllm`, `ollama` のみ。他 backend は 501 |
| Anthropic token count | `POST /v1/messages/count_tokens` | `anthropic_count_tokens` | upstream へ forwarding。telemetry instrument はしない |
| OpenAI embeddings | `POST /v1/embeddings` | `embeddings` | plan の `embed` role service へ送る。silent truncation 対策と opt-in chunking がある |
| rerank | `POST /v1/rerank` | `rerank` | plan に `rerank` role が無ければ 501。llama.cpp は embedding と rerank を同一 process で同時提供しない |
| llama.cpp FIM | `POST /infill` | `infill` | llama.cpp native endpoint。他 backend は 501 |

### 1.3 Web UI 内の操作

`GET /ui` が返す self-contained page。設定変更機能はなく、状態表示と非破壊操作だけがある。

| 機能 | 到達方法 | 識別子 | 備考 |
|---|---|---|---|
| 表示更新 | `Refresh` button | `refresh`, `load()` | 手動更新。ページは 5000 ms 間隔でも `load()` を呼ぶ |
| plan reload | `Reload plan` button | `reload`, `act("/admin/reload", "Reload")` | gateway の admin endpoint を呼ぶ |
| API key 入力 | key input + `Use key` button | `keybox`, `key`, `key-apply`, `KEY_SLOT` | key は tab の `sessionStorage` にだけ保持され、Bearer header に使われる |
| service unload | 各行の `Unload` button | `unload(name)` | confirm 後に `/admin/unload/<service>` を呼ぶ。button 自体に id は無い |
| 状態・telemetry 表示 | service table | `services`, `gw-state`, `warnings`, `serviceState` | Service/Model/Backend/Port/State/PID/Restarts/In flight/Samples/Decode/TTFT を表示 |

## 2. 核の流れ（最初の成功まで）

「最初の成功」は、この製品では **OpenAI 互換 client が gateway から最初の chat completion を受け取ること**
と定義する。操作数は人間または client が行う外部操作で数え、1 コマンド内部の subprocess や retry は数えない。

| 流れ | 操作数 | 種別 | 手順と根拠 |
|---|---:|---|---|
| README Quickstart で gateway readiness まで | 4 | **設計上の値** | 1. `install.sh` を実行、2. installer が案内する `PATH` を設定、3. `nmesh doctor`、4. `nmesh up --detach`。README 見出しは「3 コマンド」だが、これは code block 中の install/doctor/up を数えた表現で、`PATH` 設定は別に書かれている |
| README Quickstart から最初の chat 成功まで | 5 | **設計上の値。このレーンでは未確認** | 上記 4 操作に、5. client が `POST /v1/chat/completions` を `model: nmesh-auto` などで送る。README は `http://127.0.0.1:18000/v1` が使える状態を成功条件として示す |
| `scripts/e2e.py` で最初の chat 成功まで | 5 | **設計上の値。前提あり、このレーンでは未確認** | harness 内の外側から見える成功確認は 1. `doctor --json`、2. `plan --roles chat --json`、3. `up --detach --no-download --json`、4. `GET /v1/models`、5. non-streaming `POST /v1/chat/completions`。前提として実 `llama-server` と計画に合う実 GGUF が必要で、harness は間に `_link_model` で scratch home へ model を置く |
| この監査レーンで実際にできた範囲 | 2/5 | **実測** | 1. `nmesh doctor --json` は成功、2. `nmesh plan --profile profiles/t0-cpu-32gb.json --json` は成功。`scripts/e2e.py` は実 backend 不在のため exit `77` で skip し、`up` 以降と実 chat は未確認 |

実測メモ（このレーン、2026-12-14）:

- `nmesh --version` は成功し、`nmesh 0.1.0 (bench=bench-v2, probe_rules=v2:d29cef71d732c50d)` を返した。
- `nmesh doctor --json` は成功し、この実行環境では `os=linux`, `tier=T0_CPU`, GPU `0` 件、backend `ollama/magnitude/llamacpp/vllm/mlx` は全て未検出だった。測定時の free RAM budget は `348966912` bytes だったが、これは実行時点の空きメモリに依存する。
- `nmesh plan --profile profiles/t0-cpu-32gb.json --json` は exit `0` で、`simulated=true`, services `chat`, `embed` の 2 件を返した。これは fixture profile による計画シミュレーションであり、このホストで起動できることを示さない。
- `python scripts/e2e.py` は `SKIP: real llama.cpp backend unavailable` を出して exit `77` だった。実機 chat 完走は未確認。

## 3. 上限と定数

「看板」は CLI help/default または docs の値、「実効」はコード上の clamp・cap・条件。両方同じ場合は一つにまとめる。

### 3.1 ネットワーク・認証・要求サイズ

| 項目 | 値 | 根拠・備考 |
|---|---:|---|
| gateway 既定 port | `18000` | `up`, `serve`, `ui`, `connect`, `reload`, `unload`, `status`, `down`, `run`, `jobs`, `autostart` の parser default |
| port 有効範囲 | `1..65535` | `port_arg` |
| backend service port base | `18010` | `NMESH_SERVICE_PORT_BASE` 未設定時。llama.cpp/vLLM/MLX service は base から ordinal に採番し、Ollama `11434` / Magnitude `10100` は固定。非数値は 18010 fallback、範囲外は error |
| gateway bind/upstream endpoint | `127.0.0.1` | gateway は loopback に bind。nmesh が生成する llama.cpp/vLLM argv は `--host 127.0.0.1`、backend の health/proxy URL も loopback。remote proxy 変数は local endpoint では bypass される |
| gateway request body cap | `64 MiB` (`67108864` bytes) | `MAX_REQUEST_BYTES`。超過は 413 |
| remote fetch body cap | `16 MiB` (`16777216` bytes) | `bounded_get`, `bounded_read` の `_MAX_BODY_BYTES` |
| queue timeout | `120.0` s | `NMESH_QUEUE_TIMEOUT` で変更可。timeout 時は retryable 503 |
| backend connect timeout | `10.0` s | `NMESH_CONNECT_TIMEOUT` で変更可 |
| watchdog interval | `15.0` s | `NMESH_WATCHDOG_INTERVAL` で変更可 |
| idle keep-alive | `0.0` s（無効） | `NMESH_KEEP_ALIVE` で秒数を設定すると idle unload が有効化 |
| forward timeout base | `60.0` s | `FORWARD_TIMEOUT_BASE` |
| non-stream generation timeout floor | `300.0` s | `GENERATION_TIMEOUT_FLOOR` |
| swap drain timeout | `300.0` s | `SWAP_DRAIN_TIMEOUT` |
| swap load floor | `50 MiB/s` (`52428800` B/s) | `SWAP_LOAD_FLOOR_BPS` |
| swap load timeout max | `1800.0` s | `SWAP_LOAD_TIMEOUT_MAX` |
| supervisor health timeout | `120.0` s | `HEALTH_TIMEOUT` |
| restart budget | 300 s 窓で 3 回 | `MAX_RESTARTS`, `RESTART_WINDOW` |
| CORS preflight cache | `600` s | `Access-Control-Max-Age` |
| CORS 既定許可 origin | loopback のみ | `localhost`, `127.0.0.1`, `[::1]`。他は `NMESH_GATEWAY_ORIGINS`、全許可は `*` |
| 認証 | `NMESH_API_KEY` があれば Bearer 必須 | 対象 path は 1.2 の注記通り。key は `secrets.compare_digest` で比較 |
| Web UI refresh | `5000` ms | `INDEX_HTML` の `setInterval(load, 5000)` |
| job registry capacity | `256` finished records | `JobRegistry` の `capacity: int = 256`。API/CLI の list 既定は `50` |
| log lines API clamp | `1..1000` | `/logs/{service}` handler |
| runtime log cap | `5 MiB` (`5242880` bytes) | `NMESH_LOG_MAX_BYTES` で変更可。1 世代 `<service>.log.1` に rotate |
| log tail read window | `256 KiB` | `_TAIL_BYTES` |

### 3.2 Planner・ハードウェア・メモリ

| 項目 | 値 | 根拠・備考 |
|---|---:|---|
| `LAUNCH_REVISION` | `12` | launch argv/env の意味変更で増やす。保存済み `plan.json` の revision 比較に使う |
| runtime state version | `2` | `STATE_VERSION` |
| 既定 roles | `chat,code,embed` | `Policy` / `roles` / CLI default |
| 既定 min decode throughput | `8.0` tok/s | `Policy` / `min_decode_tps` |
| 既定 download warning budget | `60.0` GiB | `--allow-download-gb` / `allow_download_gb` |
| 既定 KV quant | `f16` | choices は `f16`, `q8_0` |
| 既定 budget source | `total` | choices は `total`, `free` |
| 既定 speculation | `none` | choices は `none`, `ngram`, `draft` |
| 既定 speculative tokens | `3` | `--spec-n-max` / `spec_n_max` |
| VRAM budget | 合計 VRAM × `0.92`、display GPU 時はさらに `0.8 GiB` 減算 | `_profile_budgets`。`--budget free` では free VRAM を使う |
| RAM budget | RAM × `0.70` | `_profile_budgets`。`--budget free` では available RAM を使う |
| unified memory の effective VRAM | total RAM × `0.70` | `classify_tier` / `_profile_budgets` |
| T0_CPU | dedicated VRAM `< 2 GiB` | `classify_tier`。iGPU shared memory は dedicated VRAM に入れない |
| T1_LOW | `2..<6 GiB` | `classify_tier` |
| T2_MID | `6..<12 GiB` | `classify_tier` |
| T3_HIGH | `12..<24 GiB` | `classify_tier` |
| T4_WORKSTATION | `24..<48 GiB` | `classify_tier` |
| T5_SERVER | `48 GiB+` または GPU 2 枚以上 | `classify_tier` |
| parallel slot cap | llama.cpp `8`、vLLM `32`、MLX/Ollama/Magnitude `1` | `SLOT_CAPS` |
| slot spare fraction | `0.5` | `SLOT_SPARE_FRACTION` |
| weight bits-per-weight 係数 | f16 `16.0`, q8_0 `8.5`, q6_k `6.6`, q5_k_m `5.7`, q4_k_m `4.85`, q4_0 `4.55`, mxfp4 `4.25`, q3_k_m `3.9`, q2_k `3.35` | `BPW`。見積もり係数であり実測値ではない |
| embedding BPW floor | `5.5` | `EMB_BPW_FLOOR` |
| sliding-window u-batch | `512` tokens | `SWA_UBATCH_TOKENS` |
| planner が候補に出さない quant | `mxfp4` | `UNPLANNED_QUANTS` |
| catalog 件数 | 34 件（実測） | `load_catalog()`。上限ではなく現行 bundled catalog の件数 |
| catalog roles | `chat`, `code`, `embed`, `math`, `rerank`, `tool` | `ModelSpec` / `roles` から実測 |
| catalog source keys | `hf`, `hf_gguf`, `hf_mlx`, `ollama` | bundled catalog 実測。ユーザー定義では `magnitude` も opt-in |
| catalog max_context 範囲 | `2048..262144` tokens | 現行 catalog 実測。製品上限ではない |
| catalog params 範囲 | `137000000..117000000000` | 現行 catalog 実測。製品上限ではない |
| Ollama daemon | fixed port `11434` | `service_base_url`。複数 service が共有 daemon を使う |
| Magnitude daemon | fixed port `10100`、有効 model 1 つ | README と `service_base_url`。ユーザー定義 source のみ |

### 3.3 測定・証拠・watch

| 項目 | 値 | 根拠・備考 |
|---|---:|---|
| bench harness | `bench-v2` | `BENCH_HARNESS_VERSION` |
| bench 既定 decode tokens | `128` | `--tokens` default |
| bench 既定 runs/passes | `3` / `2` | `--runs` / `--passes` default |
| bench 最小 decode tokens | `2` | `MIN_DECODE_TOKENS`。1 token では decode rate を計れない |
| bench 最大許容 measured decode | `10000.0` tok/s | `MAX_MEASURED_DECODE_TPS`。超過は輸送バースト等で測定値扱いしない |
| bench nominal prefill | `512` tokens | `measure` の `prefill_tokens: int = 512` と出力 `prefill_tokens`。README は実 token 化で約 336 tokens と記録（このレーンでは未再測） |
| planner overlay に使える prompt depth | `1024` real prompt tokens | `COMPARABLE_PROMPT_TOKENS` |
| benchmark/speculation control ratio | `0.90` | `MIN_CONTROL_RATIO` |
| eval suite size | core `16`, extended `104`, hard `130` tasks | `SUITES` 実測 |
| eval categories | `instruction`, `format`, `arithmetic`, `extraction`, `multilingual`, `compliance` | `EXTENDED_CATEGORIES` 実測 |
| eval depth default | `0` | `--depth` default |
| eval reasoning allowance default | `0` tokens | `--reasoning-allowance` default |
| token calibration default | CJK `1.0` token/char、その他 `0.25` token/char | `DEFAULT_CJK_PER_CHAR`, `DEFAULT_OTHER_PER_CHAR` |
| token calibration 採用最小 sample | `20` exact samples | `MIN_SAMPLES` |
| retrieval docs/seeds | `8` docs × `8` seeds | `RETRIEVAL_DOCS`, `RETRIEVAL_SEEDS` |
| retrieval rungs | `100,400,800,1600,2400,3000` words | `RETRIEVAL_RUNG_WORDS` |
| retrieval pass/fail/growth ratio | `0.875` / `0.5` / `1.2` | `RETRIEVAL_PASS_RATIO`, `RETRIEVAL_FAIL_RATIO`, `RETRIEVAL_GROWTH_RATIO` |
| retrieval request 数 | 432 ladder requests + 約 72 chunk-arm requests | CLI help/README。6 rungs × 8 seeds × 8 documents + query 分を含む |
| spec harness | `spec-v3` | `SPEC_HARNESS_VERSION` |
| spec 既定 repeats/n-max | `3` / `3` | `spec measure` defaults |
| spec speedup/regression threshold | `1.05` / `0.98` | `MIN_SPEEDUP`, `MAX_REGRESSION` |
| delegation 最小 repeats | `2` | `MIN_REPEATS` |
| delegation 有意水準 | `0.05` | `ALPHA` |
| orchestrate 既定 repeats | `2` | `--repeats` default |
| watch 既定 sources | `zenn,qiita` | `--sources` default |
| watch 対応 sources | `zenn`, `qiita`, `github`, `arxiv`, `hf`, `x` | `_WATCH_SOURCES` |
| watch 既定 limit | source tag/topic ごとに `20` items | `--limit` default |
| watch 既定 interval | `24` h | `--interval-hours` default |
| watch state cap | seen items/findings 各 `5000` 件 | `_bounded` の `limit: int = 5000` |
| GitHub anonymous API quota | `60` requests/h/IP | README 記載。このレーンでは未再測 |

### 3.4 永続 state と配置

`NMESH_HOME` 未設定時の root は `~/.nmesh`。相対パスの `NMESH_HOME` は呼び出し時 cwd に anchor される。
主要な管理ファイルは次の通り。

| state | 用途 |
|---|---|
| `plan.json` | 配置計画。`launch_revision` を含む |
| `state.json` | runtime supervisor の service/gateway 状態 |
| `models.yaml` | ユーザー catalog 上書き |
| `bench.json`, `embed.json`, `retrieval.json`, `epoch.json` | 速度・embedding・retrieval・host epoch 証拠 |
| `eval.json`, `context.json` | micro-eval と context-depth 証拠 |
| `spec.json`, `delegation.json` | speculative/delegation 証拠 |
| `artifacts.json`, `caps.json` | artifact/backend capability cache |
| `telemetry.json`, `tokens.json` | live telemetry と prompt-token calibration |
| `watch.json` | watch 既視 state |
| `models/`, `engines/`, `logs/`, `ollama/` | 取得済み GGUF、engine、log、Ollama 補助ファイル |
| `gateway.log`, `gateway.env` | detached gateway log と常駐化 env。`gateway.env` は POSIX で `0600` 志向 |

## 4. 確かめ方

この地図の数字を再測定・再確認する手順。依存関係は CI と同じ extras で入れる。
`/tmp` が小さい環境では pip の `TMPDIR` を広い filesystem に向ける。

```bash
python3 -m venv /path/to/venv
/path/to/venv/bin/pip install -e '.[dev,gateway,download]'
```

### 4.1 CLI と API 面の再確認

```bash
# コマンド一覧と version。23 個の top-level command が見えるはず
/path/to/venv/bin/nmesh --help
/path/to/venv/bin/nmesh --version

# コマンド parser と handler の実在確認
rg -n 'add_parser|def main\(' nmesh/cli.py
rg -n 'def _(doctor|plan|runtime|models|engine|bench|eval|evidence|watch|autotune)\b' nmesh/cli.py

# Gateway routes。24 route / 23 unique path を数えられる
rg -o '@app\.(get|post|delete)\("[^"]+"' nmesh/gateway/__init__.py | sort -u

# Web UI の要素 id
rg -n 'id="(refresh|reload|keybox|key|key-apply|services|warnings|gw-state)"|setInterval\(load, 5000\)' nmesh/gateway/ui.py
```

### 4.2 定数の再確認

```bash
rg -n 'LAUNCH_REVISION|SLOT_CAPS|BPW|EMB_BPW_FLOOR|SWA_UBATCH_TOKENS' nmesh/planner/core.py
rg -n 'MAX_REQUEST_BYTES|QUEUE_TIMEOUT|KEEP_ALIVE|CONNECT_TIMEOUT|WATCHDOG_INTERVAL|SWAP_' nmesh/gateway/__init__.py
rg -n 'HEALTH_TIMEOUT|MAX_RESTARTS|RESTART_WINDOW|STATE_VERSION' nmesh/runtime/supervisor.py
rg -n 'LOG_MAX_BYTES|_TAIL_BYTES' nmesh/runtime/logs.py
rg -n 'MIN_DECODE_TOKENS|MAX_MEASURED_DECODE_TPS' nmesh/bench/runner.py
rg -n 'RETRIEVAL_DOCS|RETRIEVAL_SEEDS|RETRIEVAL_RUNG_WORDS' nmesh/bench/retrieval.py
rg -n 'MIN_SPEEDUP|MAX_REGRESSION|MIN_CONTROL_RATIO' nmesh/spec/record.py
rg -n 'MIN_REPEATS' nmesh/orchestrate/aggregate.py
rg -n 'MIN_SAMPLES|DEFAULT_CJK_PER_CHAR|DEFAULT_OTHER_PER_CHAR' nmesh/gateway/tokens.py
```

catalog 件数・suite 件数・主な既定値は次で再測できる。

```bash
/path/to/venv/bin/python - <<'PY'
from nmesh.catalog import load_catalog
from nmesh.eval import SUITES
from nmesh.planner import LAUNCH_REVISION, Policy
print('catalog', len(load_catalog()))
print('suites', {k: len(v) for k, v in SUITES.items()})
print('launch_revision', LAUNCH_REVISION)
print('policy', Policy())
PY
```

### 4.3 核の流れの再測

```bash
# 実機検出。状態を汚さないよう scratch home を使う
export NMESH_HOME=/path/to/scratch-home
/path/to/venv/bin/nmesh doctor --json

# fixture profile の計画シミュレーション。simulated plan は保存されない
/path/to/venv/bin/nmesh plan --profile profiles/t0-cpu-32gb.json --json

# 実 backend + 実 GGUF がある場合だけ、完全な real-backend harness。
# 前提不足なら exit 77、完走なら exit 0。
unset NMESH_HOME
/path/to/venv/bin/python scripts/e2e.py
```

手動で最初の chat を再現する場合は、install/PATH 設定後に:

```bash
nmesh doctor
nmesh up --detach
curl -s http://127.0.0.1:18000/v1/models
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nmesh-auto","messages":[{"role":"user","content":"Say hello briefly."}],"max_tokens":16}'
```

`NMESH_API_KEY` を設定している場合は、health 以外の API call に
`-H "Authorization: Bearer $NMESH_API_KEY"` を付ける。

### 4.4 テストでの確認

```bash
/path/to/venv/bin/ruff check .
/path/to/venv/bin/mypy nmesh
/path/to/venv/bin/pytest -q
```

特にこの地図と対応が強いテスト:

- CLI parser/smoke: `tests/test_cli_smoke.py`, `tests/test_cli_plan_failure.py`
- API surface/proxy/limits/UI: `tests/test_api_surface.py`, `tests/test_gateway_proxy.py`, `tests/test_gateway_limits.py`, `tests/test_gateway_ui.py`
- planner/profile: `tests/test_planner.py`, `tests/test_profiles.py`
- lifecycle/log/autostart: `tests/test_lifecycle.py`, `tests/test_selfstart.py`
- evidence/bench/eval/spec/orchestrate/watch: `tests/test_evidence.py`, `tests/test_bench.py`, `tests/test_eval.py`, `tests/test_spec.py`, `tests/test_orchestrate.py`, `tests/test_watch.py`
- E2E harness 構造: `tests/test_e2e_harness.py`

## 5. 未確認と注意

- このレーンでは実 `llama-server` と実 GGUF が無く、実機の `up`、実 chat completion、bench/eval/spec/orchestrate/autotune の実行は未確認。
- README にある外部測定値（ retrieval ladder、KV precision、model quality scores など）は過去の実測記録だが、このレーンでは再測していない。上表では製品の定数として必要なものだけをコードから採っている。
- catalog 件数・max_context・params は現行 bundled catalog の実測スナップショットであり、恒久的な上限ではない。
- `nmesh plan` は成功時に実機用 `plan.json` を書く。確認だけなら `--profile` の simulated plan か、scratch `NMESH_HOME` を使う。
