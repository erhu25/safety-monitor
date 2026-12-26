# Safety Monitor

單頁網頁（127.0.0.1:8720）：啟動與監看 T1 Driver，使用兩支手機即時偵測人員，並依序管理 TM20S 的 T2–T5。人員進入只停止目前步驟，T1 保持運行，清空連續 3 秒後可恢復。真機須經 Owner 明確授權。

接續研究前先讀 [研究筆記](docs/RESEARCH-NOTES.md)：實測精度、校正失敗原因、規則取捨與未完成項目。

## 安裝

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

套件由操作者自行安裝；程式不下載、不安裝任何東西。`pipeline/` 是從 CV 專案整理進來的偵測與校正程式（來源與雜湊見 `pipeline/MANIFEST.md`）。

## 官方權重（不在 repo）

只使用 Ultralytics 官方預訓練 `yolo26n-pose.pt`。由操作者從 Ultralytics 官方發行處取得，放到 `data/models/yolo26n-pose.pt`（`data/` 不入版控），並確認 SHA-256 等於 `configs/sync_3d_tracking.json` 的 `detection.model.sha256`（`eb3bb826…522a9`）。不符則偵測拒絕啟動。

## 設定與校正

1. `cp config.example.json config.local.json`：填 SSH alias、遠端工作目錄、driver 腳本與 ROS setup。`t1_probe` 開啟時，啟動期間透過唯讀 SSH 檢查 T1 是否就緒。啟動後持續監看 T1 的 SSH 程序與輸出。
2. 複製 `configs/live_capture.json` 為 `configs/live_capture.local.json`，填兩支手機串流位址與機型（內參檔做法見 `configs/phone_intrinsics/README.md`），`arm.ssh` 填手臂電腦（讀 `/joint_states`，唯讀）。
3. 校正（2×2 AprilTag 板，ID 0–3）。校正錄製只要手機：把校正用設定的 `arm.ssh` 設為 `null`，然後：
   `python3 pipeline/live_capture.py --config <校正設定> record --run cal1 --duration 30`，再 `… calibrate --run cal1 --roi left=X,Y,W,H --roi right=X,Y,W,H`。通過後在 `runs/sessions/cal1/board_pose.json`。

## 啟動與操作

```sh
# 真實手機（沿用校正，啟動時短檢查）
python3 app.py --mode live --config config.local.json --live-config configs/live_capture.local.json --reuse-calibration runs/sessions/cal1
# 手動排練：錄影 + 假 ssh（錄影不在 repo，見下方說明）
.venv/bin/python app.py --mode rehearse --config rehearsal/config.rehearsal.json --scenario
# 自動排練（可在情境後加上截圖目錄）
SAFETY_MONITOR_PYTHON=.venv/bin/python rehearsal/run.sh full   # 另有 stop | crash | t1down
```

排練需要兩支手機同時拍攝的影片。原本使用的錄影沒有保留，也不在 repo。要排練時請自行錄製，再更新 `configs/sync_3d_tracking.json` 的 `cameras.*.video` 與 `video_sha256`、`configs/live_capture.json` 的 `rehearsal`，並放入手機內參。

1. 開啟網頁，按「啟動 T1」。T1 區塊顯示「未啟動」「啟動中」「運行中」「已結束」及最近輸出。整套流程都在同一頁操作。
2. 等 T1 顯示「運行中」，勾選「手臂停穩」「夾爪為空」，按「開始」。流程先啟動即時偵測並沿用校正。短檢查通過後才會啟動 T2–T5。
3. 頁面顯示雙手機畫面、偵測與人員狀態、連續清空 3 秒倒數、T1–T5 目前步驟、逐步紀錄、本輪掃描與抓放資料夾。沒有新的有效偵測或結果不確定，一律視為有人。
4. 按「停止」會停止目前的 T2–T5 程序並確認結束。T1 保持運行，下次由操作者按「開始」。
5. T2–T5 都結束後，按「關閉 T1」並在對話框確認。關閉分頁或結束網頁服務時，T1 會繼續在背景運行。用相同設定重開網頁服務，即可查看或關閉 T1。

## 中斷恢復

| 中斷時 | 恢復（清空連續 3 秒後） | 資料來源 |
| --- | --- | --- |
| T2 | 重跑 T2 | — |
| T3／T4（掃描） | 重啟 T3 用新 anchor，再 T4 重掃 | 新的 `scan_*` 資料夾 |
| T5（抓放） | 先按「夾爪已確認為空」，再重跑 T5 | 沿用本輪已完成的掃描路徑，不重掃 |

T1 意外結束時，頁面顯示「請確認遙控器與控制器」，停止正在執行的 T2–T5。現場確認後，操作者須手動啟動 T1，等它恢復運行才能再按「開始」。T2–T5 或偵測程序意外結束時，流程會停止並顯示原因。

## 本輪資料

遠端工作目錄下：`scan_data/pipe_scan_rgbd/scan_*/`（T3）、`scan_data/pipe_pick_place_pipeline/pipeline_*/`（T5，內含 `overlays/grasp_grounded_sam.png`、`overlays/place_apriltag.png`）。本機：`runs/monitor/<run>/events.jsonl`、`runs/sessions/<run>/`。

## 流程圖

原圖：`docs/owner-flowchart.png`。

```mermaid
flowchart TD
  A[開始：偵測就緒＋校正短檢查] -- 失敗 --> R[拒絕，不跑任何步驟]
  A -- 通過 --> C{連續 clear 3 秒}
  C --> T2[T2 地圖] --> T3[T3 記錄] --> T4[T4 掃描] --> T5[T5 抓放] --> E[完成：顯示資料夾]
  T4 -- 有人 --> S1[停 T4+T3] -- 清空 3 秒 --> T3
  T5 -- 有人 --> S2[停 T5] -- 夾爪確認＋清空 3 秒 --> T5
  T2 -- 有人 --> S3[停 T2] -- 清空 3 秒 --> T2
  X[程序意外退出／按停止] --> Z[停止，不自動重試]
```

## 驗證

```sh
python3 -m unittest discover -s tests -v
find . -name '*.py' -not -path './.venv/*' -print0 | xargs -0 -r python3 -m py_compile
python3 rehearsal/compare_commands.py <操作文件.md> /tmp/safety-monitor-rehearsal/ssh-commands.jsonl /tmp/safety-monitor-rehearsal/tm20s_ws
```
