# 手機內參

每支手機一個檔，檔名 `<型號>-<任意文字>.json`，型號只能用英數與底線。在 `live_capture` 設定的 `phones.cameras.<left|right>.model` 填同一個型號。沒有檔案或沒有填型號時，即時模式會拒絕啟動。

用 9×6 內角點、每格 25 mm 的棋盤格拍照校正，至少 15 張，涵蓋不同角度、距離與畫面位置。解析度、焦距與鏡頭要和串流時相同。以下數值只示範格式，不能直接使用：

```json
{
  "schema_version": 1,
  "camera": {"capture_settings": {"width": 1920, "height": 1080}},
  "intrinsic": {
    "calibrated_at": "2027-01-01T00:00:00Z",
    "image_size": [1920, 1080],
    "camera_matrix": [[1500.0, 0, 960.0], [0, 1500.0, 540.0], [0, 0, 1]],
    "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    "distortion_model": "opencv_plumb_bob",
    "rms_reprojection_error_px": 0.3,
    "num_images": 15,
    "per_view_errors_px": [{"index": 0, "error_px": 0.3}]
  }
}
```

`dist_coeffs` 依序是 k1、k2、p1、p2、k3。`per_view_errors_px` 每張照片一筆，筆數要等於 `num_images`。重投影誤差的中位數不得超過 3 px，p95 不得超過 8 px。
