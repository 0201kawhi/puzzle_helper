# 拼圖助手 AR v2.0 (Puzzle Helper Neural Edition)

一款採用 **Flutter + 本地端 ONNX Runtime (`onnxruntime_v2`) + C++ OpenCV (`opencv_dart`)** 打造的次世代跨平台即時 AR 拼圖輔助定位 App。全流程整合三大輕量級視覺神經網路（**EdgeSAM**、**XFeat**、**Meta DINOv3**），100% 在手機本地離線即時推論，無需伺服器或網路連線。

---

## 核心神經網路與功能亮點

1. **EdgeSAM (RepViT-m1 結構重參數化融合版) 零樣本提示去背 (`PieceSegmenter`)**
   - 直接以鏡頭中央準星或手指點擊座標作為前景正樣本提示（搭配局部視窗四角負樣本錨點），在複雜木紋桌面、切割墊格線或陰影下零樣本切出拼圖塊完整凹凸齒輪廓。
   - 自動分析輪廓四邊是否含「直邊（邊框塊）」或「雙直邊（角落塊）」，鎖定外框搜尋範圍與旋轉法線方向。

2. **XFeat 4向批次特徵網路 + USAC_MAGSAC 單應性幾何引擎 (`PuzzleMatcher` & `ReferenceMapper`)**
   - 採用 CVPR 2024 **XFeat** 輕量級 64 維局部特徵網路，單次 `Batch=4` 同步推論 `0°/90°/180°/270°` 四個方向，搭配雙向最近鄰與 **MAGSAC++ (`cv.USAC_MAGSAC`)** 單應性矩陣驗證，對外盒反光、印刷網點與斜拍變形具備強大抗干擾力。
   - 支援「1張全貌底圖 + 多張高解析局部特寫圖」自動單應性映射（含手機直拍/橫拍 4 向自動對齊），徹底消除全景拼接縫隙變形。

3. **Meta DINOv3 ConvNeXt-Tiny 稠密語義方向引擎 (`PuzzleMatcher`)**
   - 針對藍天、海面、草地、印象派筆觸等低紋理漸層拼圖塊，採用 **DINOv3 ConvNeXt-Tiny** 多尺度（Stride 8 + Stride 16）Gram-Anchored 稠密特徵網格。
   - 透過 **零均值四象限方向相關性 (Quadrant ZNCC)** 消除平滑背景基底偏差，並結合 3×3 空間峰值抑制與局部 CIE-LAB / Sobel 結構重排序，精準分辨微細色溫漸層與正確擺放朝向。

4. **即時鏡頭 AR 串流 + EMA 防手震平滑 + 定格快照點擊切換 (`ArScannerScreen`)**
   - 即時繪製 **AR 正向箭頭 (`↑ 正上方`)** 與順/逆時針旋轉指引，內建圓周角度與座標 EMA 防手震濾波。
   - 支援 **定格畫面 (Freeze Frame)** 獨立記憶體快照覆蓋層（避開 Android CameraX `resumePreview` 卡死問題），定格後仍可任意點擊畫面中不同散落拼圖塊重新啟動 EdgeSAM + XFeat + DINOv3 分析！

---

## 內建量化 ONNX 模型清單 (`assets/models/`)

| 模型檔案 | 架構來源 | 用途 | 檔案大小 |
| :--- | :--- | :--- | :--- |
| `xfeat_extractor.onnx` | `verlab/accelerated_features` (XFeat Fused) | 64維局部特徵點與描述子提取 | ~2.7 MB |
| `dinov3_dense.onnx` | `timm/convnext_tiny.dinov3_lvd1689m` (INT8) | 多尺度稠密語義網格與四向描述子 | ~14.4 MB |
| `edgesam_roi_seg.onnx` | `chongzhou/EdgeSAM` (RepViT-m1 Fused INT8) | 準星/觸控點零樣本拼圖塊輪廓分割 | ~28.0 MB |

*(如需重新匯出與執行合成拼圖端到端驗證，可執行 `python tool/export_models.py`)*

---

## 雲端自動打包 Android APK 與 iOS IPA

本專案內建 GitHub Actions 雙平台自動化建置腳本：
- **Android APK (`arm64-v8a`)**：[`.github/workflows/build_apk.yml`](.github/workflows/build_apk.yml)
- **iOS IPA (Unsigned)**：[`.github/workflows/build_ios.yml`](.github/workflows/build_ios.yml)

進入 GitHub **Actions** 分頁選擇最新完成的建置紀錄，即可在 **Artifacts** 下載 `puzzle-helper-release-apk` 解壓縮安裝測試。
