# pipeline/ 來源

從 CV 專案 tools/ 與 ros2_ws/.../ws_perception 複製（CV HEAD 6f9e1dccd867c424f66f55672716868a5f0db7ed，含當時工作樹的未提交修改）。
修改：路徑改為本套件、移除 arm-session／driver 重啟入口、rt-rehearse 加 `--warring-dir`／`--scenario`、舊 aio370_overlay→prediction_overlay、aio370_pose_draw→pose_draw。
`configs/` 的 stage18／19 設定改了路徑並重算雜湊；`inputs/` 為其輸入。

| 檔案 | sha256（前 16） |
|---|---|
| pipeline/joint_state_recorder.py | 153a9bbc070e7406 |
| pipeline/phone_intrinsics.py | 61fed5cba94f0ba8 |
| pipeline/phone_stream_recorder.py | f50c3473fbdf69b3 |
| pipeline/pose_draw.py | e764eae29e44d54d |
| pipeline/prediction_overlay.py | 5f8196bb9359e602 |
| pipeline/stage14_extrinsics_tiles.py | 7e48538fca774deb |
| pipeline/stage14_intrinsics.py | 04a5d86d687baa94 |
| pipeline/stage16_board_extrinsics.py | 5563c651f2dabeec |
| pipeline/stage18_danger_zone.py | 630524ea3cd6d94f |
| pipeline/stage18_risk_integration.py | 4e6c893dbf797fd5 |
| pipeline/stage18_stop_signal.py | 80f2e12002b4ff6c |
| pipeline/stage19_phone_to_base_audit.py | f6ccb1a8c2996d02 |
| pipeline/stage19_risk_reevaluation.py | 2d562b7b5032c574 |
| pipeline/stage20_arm_hold.py | 1f0bda9f603b8a70 |
| pipeline/stage20_board.py | 58e2810f51ea5d36 |
| pipeline/stage20_floor_single.py | dbed0bd4707434fe |
| pipeline/stage20_live.py | 664f083c4fe9e1f5 |
| pipeline/stage20_predictive.py | 6e11aac52dc666cb |
| pipeline/stage20_realtime.py | 485f3f36cb81d134 |
| pipeline/stage20_reuse.py | 9bc3a63759b0a0b5 |
| pipeline/stage20_roundtrip.py | 986b5369d004cb81 |
| pipeline/stage20_sync_3d.py | 73d9656e94aa6470 |
| pipeline/stage20_warning.py | 5669d88edce9aca6 |
| pipeline/stage20_warring_writer.py | 326b19a34a98f4cf |
| pipeline/stage21_orientation.py | 7407e8dc1b175467 |
| pipeline/stage30_network.py | fc72a2b9c7ef05a2 |
| pipeline/ws_perception/__init__.py | 14bf3e1716458667 |
| pipeline/ws_perception/detector.py | 7220e7bcbb03d7e1 |
| pipeline/ws_perception/point_tracking_3d.py | 8f76b8bf8ab43c4a |
