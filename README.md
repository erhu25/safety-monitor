# Safety Monitor

從 ROG 讀取 CV 人員警示，依序管理 TM20S 的共享地圖、錄製、掃描與抓放。T1 Driver／感測器由操作者在獨立終端啟動並保持運行。每次啟動、暫停及停止都會顯示步驟編號。

## 乾跑與設定

使用 Python 3.10 以上，僅需標準函式庫。在專案根目錄執行：

```sh
python3 robot_workflow.py
python3 -m unittest discover -s tests -v
python3 -m py_compile *.py tests/*.py
```

第一條指令會列出 T1–T5 的 SSH、工作目錄、環境設定與步驟指令。T3 的 `{anchor_session}` 與 T5 的 `{scan_recording}` 由流程在執行時帶入。測試使用本機假程序和假 SSH。原入口 `workflow.py` 轉交同一流程。

將 `config.example.json` 複製為已列入 `.gitignore` 的 `config.local.json`。由 Owner 在 ROG 帳號把 `ssh_host` 設成現場使用的 SSH alias，選填 `ssh_user`，填入遠端工作目錄、driver 腳本、ROS setup、ROG 本機 CV 狀態檔與現場校正數值。SSH 驗證採該帳號既有設定，設定檔只放 alias、帳號與路徑，主機金鑰須已由操作者確認。程式使用 `BatchMode`，需先備妥可沿用的 SSH 會話或驗證方式。

`map_ready_pattern` 與 `scan_complete_pattern` 為逐行比對的正規表示式。範例分別比對 ROS launch 啟動程序的訊息與單行 COMPLETE。請以現場已確認的 T2 就緒和 T4 完成輸出設定。T1 來源文件未提供就緒標記，由操作者在 T1 終端確認控制器就緒。

真機試跑須另獲 Owner 授權。操作順序是先在 ROG 終端執行 T1，再於另一個終端操作 T2–T5。啟動第二條指令前，由操作者確認 T1 就緒、手臂停穩且夾爪為空。

```sh
python3 robot_workflow.py --config config.local.json --driver-only --execute
python3 robot_workflow.py --config config.local.json --execute --empty-gripper-confirmed
```

流程結束時會收掉監督中的程序。確認手臂停穩後，由操作者在 T1 終端按 Ctrl-C。遠端程序群組退出的確認只代表程序已結束。實體停止延遲、驅動器內已排程的運動及現場防護仍須另獲授權驗證。

## 中斷與恢復

`monitor.py` 沿用 CV 的 v1 心跳、來源進度與連續 3 個新鮮 clear 幀判定。啟動作業或遇到人員進入後，流程須再觀察連續 3 秒有效 clear，依 ROG 單調時鐘計算。有人、clear 幀不足或來源重啟都會重置計時。資料缺失、格式錯誤、心跳／畫面逾時或倒退會結束本輪，列出原因。

| 步驟 | 程序與進入下一步的條件 | 人員進入時 | 恢復方式 |
| --- | --- | --- | --- |
| T1 | `start_robot.sh`，操作者確認 Driver、感測器與控制器就緒 | 獨立終端維持運行 | T1 意外關閉時提示確認遙控器與控制器，由操作者處理 |
| T2 | `live_mapping.launch.py` 開啟共享地圖及 RViz，觀察就緒標記 | 停止尚在啟動的 T2 | 清空 3 秒後重跑 T2 |
| T3 | 啟動 RGB-D／TF 記錄器，收到 `SCAN_RGBD_WAITING` 才進入 T4 | 停止 T3，T2 繼續發布地圖 | 清空 3 秒後用新 anchor 重跑 T3 |
| T4 | 從目前位置掃描。等待掃描完成標記、T3 的 `SCAN_RGBD_COMPLETE` 和兩程序成功退出 | 先停止 T4，再停止本次掃描相依的 T3 | 清空 3 秒後從 T3 建立新錄製，再執行 T4 |
| T5 | 以本次 T3 路徑執行精定位與抓放。收到 `PIPELINE_SESSION`、狀態 `PICK_PLACE_COMMANDS_COMPLETE`，且程序成功退出 | 停止 T5，保留 T2 與本輪錄製 | 連續 clear 3 秒後以同一路徑重跑 T5。若 T5 可能已啟動，須先由操作者確認夾爪為空 |

T5 中斷後若可能已啟動，會提示操作者在現場確認手臂停穩、工件與夾爪狀態。確認夾爪為空後，在啟動流程的終端輸入 `EMPTY` 並按 Enter。連續 clear 3 秒且取得確認後才重跑。每次 T5 中斷都重新判斷是否需要確認。若 SSH 尚未送出允許啟動的心跳，確認程序停止後可直接等 clear。已回報成功並正常退出的 T5 視為完成。

T2–T5 分別由 SSH 遠端監督程序管理程序群組。關閉 SSH 命令的輸入或輸入心跳逾時會觸發群組停止，由遠端確認群組已退出。無法確認停止時會中止流程。程序提前退出時會顯示步驟與 exit code，提示檢查遙控器及控制器設定，等待操作者處理。

## 本次資料

下列路徑皆相對於設定中的遠端 workspace。

| 資料 | 存放位置 |
| --- | --- |
| 原始房間點雲 | scan_data/middle_direct_*/ |
| 共享地圖 | scan_data/shared_maps/live_middle_direct_*/v*/ |
| RGB-D／TF | scan_data/pipe_scan_rgbd/scan_*/，每次啟動 T3 產生帶 UTC 時間戳的唯一 `--anchor-session`，以該次 `SCAN_RGBD_COMPLETE` 回報的完整路徑為準 |
| 精定位與抓放 | scan_data/pipe_pick_place_pipeline/pipeline_*/，每次 T5 啟動的 `PIPELINE_SESSION` 路徑會顯示在終端，重跑須回報新路徑。用該路徑開啟 overlays/grasp_grounded_sam.png 與 overlays/place_apriltag.png |

## 流程圖

```mermaid
flowchart TD
  subgraph V["視覺與規劃"]
    direction LR
    V1["T4 房間點雲"] --> V2["T5 點雲候選 → 精定位 → AprilTag 放置定位"]
  end
  subgraph R["機械手臂"]
    direction LR
    D["T1 Driver／感測器<br/>獨立終端常開"] --> M["T2 地圖／RViz"]
    M --> B["T3 新的錄製 anchor"]
    B -- "記錄器就緒" --> S["T4 房間掃描"]
    S -- "T3 與 T4 完成，採本次錄製" --> P["T5 抓取／放置與疊圖"]
    P --> E["完成"]
  end
  subgraph C["安全監測"]
    direction LR
    A["手機校正 → 人員偵測／3D 追蹤"] --> H{"CV 狀態"}
    H -- "有人或未達 clear" --> X["停止目前步驟"]
    X -- "T2／T3／T4 被中斷" --> G["連續 clear 3 秒"]
    G -- "T2 或 T3 被中斷" --> Y["重跑被中斷步驟"]
    G -- "T4 被中斷" --> Z["T3 新資料夾 → T4"]
    X -- "T5 被中斷" --> Q{"T5 可能已啟動？"}
    Q -- "是" --> O["操作者確認夾爪為空"]
    Q -- "否" --> W["連續 clear 3 秒"]
    O --> W
    W --> K["用本輪 T3 路徑重跑 T5<br/>顯示新的 PIPELINE_SESSION"]
    H -- "資料異常或程序提早退出" --> F["結束本輪並提示原因"]
  end
  B --> V1
  V2 --> P
  H -. "持續監看 T2–T5" .-> M
  Y -.-> M
  Y -.-> B
  Z -.-> B
  K -.-> P
```

## QA 檢查項目

- 以假 SSH 執行 `--execute`，逐行核對操作文件中的 T1–T5，含 `cd`、`source`、ROS 環境、參數、唯一 anchor 與錄製路徑替換。確認設定中的 SSH alias 生效，乾跑只列指令，範例設定沒有私有值。
- 驗證 T2／T3／T4 暫停後連續 clear 3 秒才重跑，並核對 T3／T4 每次重新掃描的 anchor 與錄製路徑。
- 驗證 T5 只停止本步驟，等 clear 並在需要時取得夾爪確認。以假 SSH 核對重跑沿用同一條 `SCAN_RGBD_COMPLETE:` 路徑、帶 `--empty-gripper-confirmed` 且顯示新的 `PIPELINE_SESSION`。若重複回報工作階段或程序自行提前退出，流程會停下。
- 核對程序群組停止確認、輸入心跳逾時、尚未確認 clear 時禁止啟動，以及流程圖、恢復表與資料路徑的一致性。執行全部單元測試及 `py_compile`。

以 `python3 scan_history.py` 檢查此獨立 Git 儲存庫已提交的歷史，掃描報告輸出命中數量與大小。
