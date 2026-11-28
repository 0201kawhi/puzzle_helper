import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:onnxruntime_v2/onnxruntime_v2.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'model_asset_manager.dart';

/// XFeat 局部特徵點與 64 維單位描述子提取結果
class XFeatKeypoints {
  final int count;

  /// 長度為 [count * 2] 的座標陣列 (x0, y0, x1, y1, ...)，單位為原始輸入影像像素
  final Float32List xy;

  /// 長度為 [count] 的關鍵點可靠度分數
  final Float32List scores;

  /// 長度為 [count * 64] 的 L2 正規化描述子
  final Float32List descriptors;

  const XFeatKeypoints({
    required this.count,
    required this.xy,
    required this.scores,
    required this.descriptors,
  });

  static final empty = XFeatKeypoints(
    count: 0,
    xy: Float32List(0),
    scores: Float32List(0),
    descriptors: Float32List(0),
  );
}

/// Meta DINOv3 ConvNeXt-Tiny 稠密多尺度語義特徵網格
class DinoDenseGrid {
  final int gridH;
  final int gridW;
  static const int channels = 288;

  /// 長度為 [gridH * gridW * 288] 的 Row-major L2 正規化特徵向量
  final Float32List features;

  const DinoDenseGrid({
    required this.gridH,
    required this.gridW,
    required this.features,
  });
}

/// 單一旋轉方向下的拼圖塊 DINOv3 方向語義描述子 + 精細 LAB 色彩塊
class DinoPieceDescriptor {
  /// 正交旋轉角 (0, 90, 180, 270)
  final int orthoAngleDeg;

  /// 2x2 象限方向語義向量 (長度 4 * 288 = 1152，整體 L2 正規化)
  final Float32List directional2x2;

  /// 1x1 整體核心語義向量 (長度 288，L2 正規化)
  final Float32List core1x1;

  /// 32x32 局部 LAB 色彩圖 (供 Top-K 語義候選做細微漸層色差重排序，由呼叫端 dispose)
  final cv.Mat labPatch32;

  /// 32x32 有效內部遮罩 (uint8)
  final cv.Mat maskPatch32;

  const DinoPieceDescriptor({
    required this.orthoAngleDeg,
    required this.directional2x2,
    required this.core1x1,
    required this.labPatch32,
    required this.maskPatch32,
  });

  void dispose() {
    labPatch32.dispose();
    maskPatch32.dispose();
  }
}

/// EdgeSAM 提示詞分割回傳結果（全畫面座標下的二值遮罩與信心分數）
class EdgeSamMaskResult {
  final cv.Mat fullFrameMask;
  final cv.Rect roiInFrame;
  final double confidence;

  const EdgeSamMaskResult({
    required this.fullFrameMask,
    required this.roiInFrame,
    required this.confidence,
  });
}

/// 統一封裝 XFeat、DINOv3 與 EdgeSAM 三大行動端 ONNX 模型推論引擎
///
/// 專為常駐於背景視覺 Isolate 設計，嚴格控管所有 C++ FFI 張量記憶體釋放，零記憶體洩漏。
class OrtVisionEngine {
  static const int edgeSamInputSize = 384;
  static const int edgeSamMaskSize = edgeSamInputSize ~/ 4; // 96
  static bool _envInitialized = false;

  OrtSessionOptions? _sessionOptions;
  OrtRunOptions? _runOptions;
  OrtSession? _xfeatSession;
  OrtSession? _dinov3Session;
  OrtSession? _edgeSamSession;
  bool _isInitialized = false;

  bool get isInitialized => _isInitialized;

  /// 初始化 ONNX Runtime 環境與三個神經網路 Session
  void initialize(AiModelPaths paths, {int intraThreads = 4}) {
    disposeSync();

    if (!_envInitialized) {
      OrtEnv.instance.init(
        level: OrtLoggingLevel.error,
        logId: 'PuzzleHelperORT',
      );
      _envInitialized = true;
    }

    final options = OrtSessionOptions();
    options.setIntraOpNumThreads(intraThreads);
    options.setInterOpNumThreads(1);
    options.setSessionExecutionMode(OrtSessionExecutionMode.ortSequential);
    options.setSessionGraphOptimizationLevel(
      GraphOptimizationLevel.ortEnableAll,
    );

    if (Platform.isIOS) {
      try {
        options.appendCoreMLProvider(CoreMLFlags.useNone);
      } catch (_) {}
    }
    try {
      options.appendXnnpackProvider();
    } catch (_) {}
    try {
      options.appendCPUProvider(CPUFlags.useArena);
    } catch (_) {}

    _sessionOptions = options;
    _runOptions = OrtRunOptions();

    _xfeatSession = OrtSession.fromFile(
      File(paths.xfeatExtractorPath),
      options,
    );
    _dinov3Session = OrtSession.fromFile(
      File(paths.dinov3DensePath),
      options,
    );
    _edgeSamSession = OrtSession.fromFile(
      File(paths.edgeSamRoiSegPath),
      options,
    );
    _isInitialized = true;
  }

  /// 對單張參考圖（全貌底圖或高解析局部特寫圖）提取 XFeat 特徵點與 64 維描述子
  XFeatKeypoints extractXFeatSingle(
    cv.Mat grayOrBgr, {
    int maxDim = 1024,
    int topK = 2048,
    cv.Mat? validMask,
  }) {
    if (!_isInitialized || _xfeatSession == null || grayOrBgr.isEmpty) {
      return XFeatKeypoints.empty;
    }

    final int origW = grayOrBgr.cols;
    final int origH = grayOrBgr.rows;
    final cv.Mat gray = grayOrBgr.channels == 1
        ? grayOrBgr.clone()
        : cv.cvtColor(grayOrBgr, cv.COLOR_BGR2GRAY);

    final double scale = math.max(origW, origH) > maxDim
        ? maxDim / math.max(origW, origH)
        : 1.0;
    final int netW = _roundToMultiple((origW * scale).round(), 32, minVal: 64);
    final int netH = _roundToMultiple((origH * scale).round(), 32, minVal: 64);

    final cv.Mat resizedGray = (netW == origW && netH == origH)
        ? gray
        : cv.resize(gray, (netW, netH));
    if (!identical(resizedGray, gray)) {
      gray.dispose();
    }

    final cv.Mat contGray =
        resizedGray.isContinuous ? resizedGray : resizedGray.clone();
    if (!identical(contGray, resizedGray)) {
      resizedGray.dispose();
    }

    OrtValueTensor? grayTensor;
    OrtValueTensor? topKTensor;
    List<OrtValue?>? outputs;

    try {
      final int numPixels = netW * netH;
      final Uint8List srcBytes = contGray.data;
      final Float32List inputFloats = Float32List(numPixels);
      const double inv255 = 1.0 / 255.0;
      for (int i = 0; i < numPixels; i++) {
        inputFloats[i] = srcBytes[i] * inv255;
      }

      final int safeTopK = math.min(topK, (netW * netH) ~/ 4);
      grayTensor = OrtValueTensor.createTensorWithDataList(
        inputFloats,
        [1, 1, netH, netW],
      );
      topKTensor = OrtValueTensor.createTensorWithDataList(
        Int64List.fromList([safeTopK]),
        [1],
      );

      outputs = _xfeatSession!.run(_runOptions!, {
        'gray': grayTensor,
        'top_k': topKTensor,
      });

      final rawKpts = _toFloat32List(outputs[0]?.value);
      final rawScores = _toFloat32List(outputs[1]?.value);
      final rawDesc = _toFloat32List(outputs[2]?.value);

      final double sx = origW / netW;
      final double sy = origH / netH;

      cv.Mat? contMask;
      Uint8List? maskBytes;
      if (validMask != null && !validMask.isEmpty) {
        contMask = validMask.isContinuous ? validMask : validMask.clone();
        maskBytes = contMask.data;
      }

      try {
        final validIndices = <int>[];
        for (int i = 0; i < safeTopK && i < rawScores.length; i++) {
          if (rawScores[i] <= 1e-4) continue;
          final double px = rawKpts[i * 2] * sx;
          final double py = rawKpts[i * 2 + 1] * sy;
          if (maskBytes != null && contMask != null) {
            final int mx = px.round().clamp(0, contMask.cols - 1);
            final int my = py.round().clamp(0, contMask.rows - 1);
            if (maskBytes[my * contMask.cols + mx] < 128) continue;
          }
          validIndices.add(i);
        }

        final int m = validIndices.length;
        if (m == 0) return XFeatKeypoints.empty;

        final outXY = Float32List(m * 2);
        final outScores = Float32List(m);
        final outDesc = Float32List(m * 64);

        for (int outIdx = 0; outIdx < m; outIdx++) {
          final int srcIdx = validIndices[outIdx];
          outXY[outIdx * 2] = rawKpts[srcIdx * 2] * sx;
          outXY[outIdx * 2 + 1] = rawKpts[srcIdx * 2 + 1] * sy;
          outScores[outIdx] = rawScores[srcIdx];
          final int dSrc = srcIdx * 64;
          final int dDst = outIdx * 64;
          for (int d = 0; d < 64; d++) {
            outDesc[dDst + d] = rawDesc[dSrc + d];
          }
        }

        return XFeatKeypoints(
          count: m,
          xy: outXY,
          scores: outScores,
          descriptors: outDesc,
        );
      } finally {
        if (contMask != null && !identical(contMask, validMask)) {
          contMask.dispose();
        }
      }
    } finally {
      contGray.dispose();
      _releaseOutputs(outputs);
      grayTensor?.release();
      topKTensor?.release();
    }
  }

  /// 單次 Batch=4 推論同時提取拼圖塊在 [0°, 90°, 180°, 270°] 四個正交方向的 XFeat 特徵
  List<XFeatKeypoints> extractXFeat4Orientations({
    required cv.Mat alignedGray,
    required cv.Mat alignedMask,
    int patchSize = 192,
    int topK = 192,
  }) {
    if (!_isInitialized || _xfeatSession == null || alignedGray.isEmpty) {
      return List.filled(4, XFeatKeypoints.empty);
    }

    final int sz = _roundToMultiple(patchSize, 32, minVal: 96);
    final baseGray = cv.resize(alignedGray, (sz, sz));
    final baseMask = cv.resize(
      alignedMask,
      (sz, sz),
      interpolation: cv.INTER_NEAREST,
    );

    final rotGrays = <cv.Mat>[
      baseGray,
      cv.rotate(baseGray, cv.ROTATE_90_CLOCKWISE),
      cv.rotate(baseGray, cv.ROTATE_180),
      cv.rotate(baseGray, cv.ROTATE_90_COUNTERCLOCKWISE),
    ];
    final rotMasks = <cv.Mat>[
      baseMask,
      cv.rotate(baseMask, cv.ROTATE_90_CLOCKWISE),
      cv.rotate(baseMask, cv.ROTATE_180),
      cv.rotate(baseMask, cv.ROTATE_90_COUNTERCLOCKWISE),
    ];

    // 原始對齊影像在 4 個正交方向下的實際像素寬高
    final origDims = <(int, int)>[
      (alignedGray.cols, alignedGray.rows),
      (alignedGray.rows, alignedGray.cols),
      (alignedGray.cols, alignedGray.rows),
      (alignedGray.rows, alignedGray.cols),
    ];

    OrtValueTensor? batchTensor;
    OrtValueTensor? topKTensor;
    List<OrtValue?>? outputs;

    try {
      final int planeLen = sz * sz;
      final batchFloats = Float32List(4 * planeLen);
      const double inv255 = 1.0 / 255.0;

      for (int b = 0; b < 4; b++) {
        final contG =
            rotGrays[b].isContinuous ? rotGrays[b] : rotGrays[b].clone();
        final bytes = contG.data;
        final int offset = b * planeLen;
        for (int i = 0; i < planeLen; i++) {
          batchFloats[offset + i] = bytes[i] * inv255;
        }
        if (!identical(contG, rotGrays[b])) contG.dispose();
      }

      batchTensor = OrtValueTensor.createTensorWithDataList(
        batchFloats,
        [4, 1, sz, sz],
      );
      topKTensor = OrtValueTensor.createTensorWithDataList(
        Int64List.fromList([topK]),
        [1],
      );

      outputs = _xfeatSession!.run(_runOptions!, {
        'gray': batchTensor,
        'top_k': topKTensor,
      });

      final rawKpts = _toFloat32List(outputs[0]?.value);
      final rawScores = _toFloat32List(outputs[1]?.value);
      final rawDesc = _toFloat32List(outputs[2]?.value);

      final results = <XFeatKeypoints>[];
      for (int b = 0; b < 4; b++) {
        final contM =
            rotMasks[b].isContinuous ? rotMasks[b] : rotMasks[b].clone();
        final maskBytes = contM.data;
        final (int origW, int origH) = origDims[b];
        final double sx = origW / sz;
        final double sy = origH / sz;

        final validIdx = <int>[];
        final int baseIdx = b * topK;
        for (int k = 0; k < topK; k++) {
          final int gIdx = baseIdx + k;
          if (gIdx >= rawScores.length || rawScores[gIdx] <= 1e-4) continue;
          final double kx = rawKpts[gIdx * 2];
          final double ky = rawKpts[gIdx * 2 + 1];
          final int mx = kx.round().clamp(0, sz - 1);
          final int my = ky.round().clamp(0, sz - 1);
          if (maskBytes[my * sz + mx] < 128) continue;
          validIdx.add(gIdx);
        }
        if (!identical(contM, rotMasks[b])) contM.dispose();

        final int m = validIdx.length;
        if (m == 0) {
          results.add(XFeatKeypoints.empty);
          continue;
        }

        final outXY = Float32List(m * 2);
        final outScores = Float32List(m);
        final outDesc = Float32List(m * 64);

        for (int j = 0; j < m; j++) {
          final int gIdx = validIdx[j];
          outXY[j * 2] = rawKpts[gIdx * 2] * sx;
          outXY[j * 2 + 1] = rawKpts[gIdx * 2 + 1] * sy;
          outScores[j] = rawScores[gIdx];
          final int dSrc = gIdx * 64;
          final int dDst = j * 64;
          for (int d = 0; d < 64; d++) {
            outDesc[dDst + d] = rawDesc[dSrc + d];
          }
        }

        results.add(
          XFeatKeypoints(
            count: m,
            xy: outXY,
            scores: outScores,
            descriptors: outDesc,
          ),
        );
      }

      return results;
    } finally {
      for (final m in rotGrays) {
        m.dispose();
      }
      for (final m in rotMasks) {
        m.dispose();
      }
      _releaseOutputs(outputs);
      batchTensor?.release();
      topKTensor?.release();
    }
  }

  /// 對參考圖提取保持長寬比的 Meta DINOv3 稠密語義特徵網格
  DinoDenseGrid? extractDinoDenseGrid(
    cv.Mat bgr, {
    int targetLongestSide = 576,
  }) {
    if (!_isInitialized || _dinov3Session == null || bgr.isEmpty) {
      return null;
    }

    final int origW = bgr.cols;
    final int origH = bgr.rows;
    final double scale = targetLongestSide / math.max(origW, origH);
    final int netW = _roundToMultiple((origW * scale).round(), 16, minVal: 128);
    final int netH = _roundToMultiple((origH * scale).round(), 16, minVal: 128);

    final resizedBgr = cv.resize(bgr, (netW, netH));
    final contBgr = resizedBgr.isContinuous ? resizedBgr : resizedBgr.clone();
    if (!identical(contBgr, resizedBgr)) {
      resizedBgr.dispose();
    }

    OrtValueTensor? rgbTensor;
    List<OrtValue?>? outputs;

    try {
      final int planeLen = netW * netH;
      final rgbFloats = Float32List(3 * planeLen);
      final Uint8List bgrBytes = contBgr.data;

      for (int i = 0; i < planeLen; i++) {
        final int bIdx = i * 3;
        rgbFloats[i] = bgrBytes[bIdx + 2].toDouble(); // R
        rgbFloats[planeLen + i] = bgrBytes[bIdx + 1].toDouble(); // G
        rgbFloats[2 * planeLen + i] = bgrBytes[bIdx].toDouble(); // B
      }

      rgbTensor = OrtValueTensor.createTensorWithDataList(
        rgbFloats,
        [1, 3, netH, netW],
      );

      outputs = _dinov3Session!.run(_runOptions!, {'rgb': rgbTensor});
      final featFlat = _toFloat32List(outputs[0]?.value);
      final shapeInfo = _toIntList(outputs[1]?.value);

      final int gh = shapeInfo.length >= 3 ? shapeInfo[1] : (netH ~/ 16);
      final int gw = shapeInfo.length >= 3 ? shapeInfo[2] : (netW ~/ 16);
      if (featFlat.length < gh * gw * DinoDenseGrid.channels) {
        return null;
      }

      return DinoDenseGrid(
        gridH: gh,
        gridW: gw,
        features: featFlat,
      );
    } finally {
      contBgr.dispose();
      _releaseOutputs(outputs);
      rgbTensor?.release();
    }
  }

  /// 單次 Batch=4 推論提取拼圖塊四個正交方向的 DINOv3 2x2 方向語義描述子與遮罩色彩圖
  List<DinoPieceDescriptor> extractDinoPiece4Orientations({
    required cv.Mat alignedBgr,
    required cv.Mat alignedLab,
    required cv.Mat alignedMask,
  }) {
    if (!_isInitialized ||
        _dinov3Session == null ||
        alignedBgr.isEmpty ||
        alignedLab.isEmpty) {
      return const [];
    }

    const int innerSz = 96;
    const int padPx = 16;
    const int netSz = 128; // inner 96x96 + 4邊各 16px BORDER_REPLICATE 護城河，徹底消除 ConvNeXt 7x7 零填充邊界假影
    const int cDim = DinoDenseGrid.channels; // 288

    // 以有效內部區域的平均色彩填充遮罩外部背景，避免背景邊界干擾卷積語義特徵
    final meanBgr = cv.mean(alignedBgr, mask: alignedMask);
    final filledBgr = cv.Mat.fromScalar(
      alignedBgr.rows,
      alignedBgr.cols,
      cv.MatType.CV_8UC3,
      cv.Scalar(meanBgr.val1, meanBgr.val2, meanBgr.val3, 0),
    );
    alignedBgr.copyTo(filledBgr, mask: alignedMask);

    final innerBgr96 = cv.resize(filledBgr, (innerSz, innerSz));
    filledBgr.dispose();
    final baseBgr128 = cv.copyMakeBorder(
      innerBgr96,
      padPx,
      padPx,
      padPx,
      padPx,
      cv.BORDER_REPLICATE,
    );
    innerBgr96.dispose();

    final innerMask96 = cv.resize(
      alignedMask,
      (innerSz, innerSz),
      interpolation: cv.INTER_NEAREST,
    );
    final baseMask128 = cv.copyMakeBorder(
      innerMask96,
      padPx,
      padPx,
      padPx,
      padPx,
      cv.BORDER_CONSTANT,
      value: cv.Scalar.all(0),
    );
    innerMask96.dispose();
    final baseLab32 = cv.resize(alignedLab, (32, 32));
    final baseMask32 = cv.resize(
      alignedMask,
      (32, 32),
      interpolation: cv.INTER_NEAREST,
    );

    const orthoAngles = [0, 90, 180, 270];
    final rotBgr128 = <cv.Mat>[
      baseBgr128,
      cv.rotate(baseBgr128, cv.ROTATE_90_CLOCKWISE),
      cv.rotate(baseBgr128, cv.ROTATE_180),
      cv.rotate(baseBgr128, cv.ROTATE_90_COUNTERCLOCKWISE),
    ];
    final baseMask8 =
        cv.resize(baseMask128, (8, 8), interpolation: cv.INTER_AREA);
    baseMask128.dispose();
    final rotMask8 = <cv.Mat>[
      baseMask8,
      cv.rotate(baseMask8, cv.ROTATE_90_CLOCKWISE),
      cv.rotate(baseMask8, cv.ROTATE_180),
      cv.rotate(baseMask8, cv.ROTATE_90_COUNTERCLOCKWISE),
    ];

    final rotLab32 = <cv.Mat>[
      baseLab32,
      cv.rotate(baseLab32, cv.ROTATE_90_CLOCKWISE),
      cv.rotate(baseLab32, cv.ROTATE_180),
      cv.rotate(baseLab32, cv.ROTATE_90_COUNTERCLOCKWISE),
    ];
    final rotMask32 = <cv.Mat>[
      baseMask32,
      cv.rotate(baseMask32, cv.ROTATE_90_CLOCKWISE),
      cv.rotate(baseMask32, cv.ROTATE_180),
      cv.rotate(baseMask32, cv.ROTATE_90_COUNTERCLOCKWISE),
    ];

    OrtValueTensor? batchRgbTensor;
    List<OrtValue?>? outputs;

    try {
      const int planeLen = netSz * netSz;
      final batchFloats = Float32List(4 * 3 * planeLen);

      for (int b = 0; b < 4; b++) {
        final contB =
            rotBgr128[b].isContinuous ? rotBgr128[b] : rotBgr128[b].clone();
        final bgrBytes = contB.data;
        final int batchBase = b * 3 * planeLen;
        for (int i = 0; i < planeLen; i++) {
          final int s = i * 3;
          batchFloats[batchBase + i] = bgrBytes[s + 2].toDouble();
          batchFloats[batchBase + planeLen + i] = bgrBytes[s + 1].toDouble();
          batchFloats[batchBase + 2 * planeLen + i] = bgrBytes[s].toDouble();
        }
        if (!identical(contB, rotBgr128[b])) contB.dispose();
      }

      batchRgbTensor = OrtValueTensor.createTensorWithDataList(
        batchFloats,
        [4, 3, netSz, netSz],
      );

      outputs = _dinov3Session!.run(_runOptions!, {'rgb': batchRgbTensor});
      final rawFlat = _toFloat32List(outputs[0]?.value);
      if (rawFlat.length < 4 * 8 * 8 * cDim) {
        for (final m in rotLab32) {
          m.dispose();
        }
        for (final m in rotMask32) {
          m.dispose();
        }
        return const [];
      }

      final descriptors = <DinoPieceDescriptor>[];
      for (int b = 0; b < 4; b++) {
        final contM8 =
            rotMask8[b].isContinuous ? rotMask8[b] : rotMask8[b].clone();
        final m8Bytes = contM8.data;

        final dir2x2 = Float32List(4 * cDim);
        final core1x1 = Float32List(cDim);
        final int featBase = b * 64 * cDim;

        // 取中央 6x6 網格劃分為 2x2 象限 (y: 1..3 / 4..6, x: 1..3 / 4..6)，兼具去邊緣干擾與方向性
        for (int qy = 0; qy < 2; qy++) {
          for (int qx = 0; qx < 2; qx++) {
            final int qIdx = qy * 2 + qx;
            final int qOffset = qIdx * cDim;
            double weightSum = 0.0;

            for (int dy = 0; dy < 3; dy++) {
              final int gy = 1 + qy * 3 + dy;
              for (int dx = 0; dx < 3; dx++) {
                final int gx = 1 + qx * 3 + dx;
                final double w = math.max(0.15, m8Bytes[gy * 8 + gx] / 255.0);
                weightSum += w;
                final int cellOff = featBase + (gy * 8 + gx) * cDim;
                for (int c = 0; c < cDim; c++) {
                  final double v = rawFlat[cellOff + c] * w;
                  dir2x2[qOffset + c] += v;
                  core1x1[c] += v;
                }
              }
            }

            if (weightSum > 1e-6) {
              _l2NormalizeSubrange(dir2x2, qOffset, cDim, scale: 1.0);
            }
          }
        }

        // 消除 4 象限共同的平滑背景基底偏差 (Zero-Mean Quadrant Whitening)，突顯純方向性語義梯度
        for (int c = 0; c < cDim; c++) {
          final double meanQ = 0.25 *
              (dir2x2[c] +
                  dir2x2[cDim + c] +
                  dir2x2[2 * cDim + c] +
                  dir2x2[3 * cDim + c]);
          dir2x2[c] -= meanQ;
          dir2x2[cDim + c] -= meanQ;
          dir2x2[2 * cDim + c] -= meanQ;
          dir2x2[3 * cDim + c] -= meanQ;
        }
        _l2NormalizeSubrange(dir2x2, 0, 4 * cDim, scale: 1.0);
        _l2NormalizeSubrange(core1x1, 0, cDim, scale: 1.0);
        if (!identical(contM8, rotMask8[b])) contM8.dispose();

        descriptors.add(
          DinoPieceDescriptor(
            orthoAngleDeg: orthoAngles[b],
            directional2x2: dir2x2,
            core1x1: core1x1,
            labPatch32: rotLab32[b],
            maskPatch32: rotMask32[b],
          ),
        );
      }

      return descriptors;
    } catch (_) {
      for (final m in rotLab32) {
        m.dispose();
      }
      for (final m in rotMask32) {
        m.dispose();
      }
      return const [];
    } finally {
      for (final m in rotBgr128) {
        m.dispose();
      }
      for (final m in rotMask8) {
        m.dispose();
      }
      _releaseOutputs(outputs);
      batchRgbTensor?.release();
    }
  }

  /// 使用 EdgeSAM 提示分割網路，在任意木紋/雜亂桌面上根據準星或點擊座標零樣本切出目標拼圖塊遮罩
  EdgeSamMaskResult? segmentPieceAtPoint({
    required cv.Mat frameBgr,
    required double targetNormX,
    required double targetNormY,
  }) {
    if (!_isInitialized || _edgeSamSession == null || frameBgr.isEmpty) {
      return null;
    }

    final int frameW = frameBgr.cols;
    final int frameH = frameBgr.rows;
    if (frameW < 64 || frameH < 64) return null;

    final int targetPxX =
        (targetNormX * frameW).round().clamp(4, frameW - 5);
    final int targetPxY =
        (targetNormY * frameH).round().clamp(4, frameH - 5);

    // 擷取涵蓋拼圖塊完整凹凸齒與周邊桌面背景的正方形局部視窗
    final int roiSide =
        (math.min(frameW, frameH) * 0.72).round().clamp(64, math.min(frameW, frameH));
    final int roiX =
        (targetPxX - roiSide ~/ 2).clamp(0, math.max(0, frameW - roiSide));
    final int roiY =
        (targetPxY - roiSide ~/ 2).clamp(0, math.max(0, frameH - roiSide));
    final int roiW = math.min(roiSide, frameW - roiX);
    final int roiH = math.min(roiSide, frameH - roiY);
    final roiRect = cv.Rect(roiX, roiY, roiW, roiH);

    // 精確計算點擊點在局部 ROI 內的相對位置（即使點擊靠近畫面邊緣導致視窗截斷也 100% 精準對齊）
    final double promptX =
        ((targetPxX - roiX) / roiW * edgeSamInputSize).clamp(6.0, edgeSamInputSize - 6.0);
    final double promptY =
        ((targetPxY - roiY) / roiH * edgeSamInputSize).clamp(6.0, edgeSamInputSize - 6.0);

    final roiCrop = frameBgr.region(roiRect);
    final resized384 = cv.resize(roiCrop, (edgeSamInputSize, edgeSamInputSize));
    roiCrop.dispose();
    final cont384 = resized384.isContinuous ? resized384 : resized384.clone();
    if (!identical(cont384, resized384)) {
      resized384.dispose();
    }

    OrtValueTensor? rgbTensor;
    OrtValueTensor? coordsTensor;
    OrtValueTensor? labelsTensor;
    List<OrtValue?>? outputs;

    try {
      const int planeLen = edgeSamInputSize * edgeSamInputSize;
      final rgbFloats = Float32List(3 * planeLen);
      final Uint8List bgrBytes = cont384.data;
      for (int i = 0; i < planeLen; i++) {
        final int s = i * 3;
        rgbFloats[i] = bgrBytes[s + 2].toDouble();
        rgbFloats[planeLen + i] = bgrBytes[s + 1].toDouble();
        rgbFloats[2 * planeLen + i] = bgrBytes[s].toDouble();
      }

      // 建立 1 個前景正樣本點 + 遠離前景點的四角背景負樣本錨點，防止模型誤將整張桌面當成目標
      final coordsList = <double>[promptX, promptY];
      final labelsList = <double>[1.0];
      const double margin = 12.0;
      final double farEdge = edgeSamInputSize - margin;
      final bgAnchors = <(double, double)>[
        (margin, margin),
        (farEdge, margin),
        (farEdge, farEdge),
        (margin, farEdge),
      ];
      for (final (ax, ay) in bgAnchors) {
        final double dist = math.sqrt(
          (ax - promptX) * (ax - promptX) + (ay - promptY) * (ay - promptY),
        );
        if (dist > edgeSamInputSize * 0.18) {
          coordsList.add(ax);
          coordsList.add(ay);
          labelsList.add(0.0);
        }
      }

      final int numPts = labelsList.length;
      rgbTensor = OrtValueTensor.createTensorWithDataList(
        rgbFloats,
        [1, 3, edgeSamInputSize, edgeSamInputSize],
      );
      coordsTensor = OrtValueTensor.createTensorWithDataList(
        Float32List.fromList(coordsList),
        [1, numPts, 2],
      );
      labelsTensor = OrtValueTensor.createTensorWithDataList(
        Float32List.fromList(labelsList),
        [1, numPts],
      );

      outputs = _edgeSamSession!.run(_runOptions!, {
        'rgb': rgbTensor,
        'point_coords': coordsTensor,
        'point_labels': labelsTensor,
      });

      final masksFlat = _toFloat32List(outputs[0]?.value);
      final scoresFlat = _toFloat32List(outputs[1]?.value);
      const int maskPlane = edgeSamMaskSize * edgeSamMaskSize; // 96 * 96 = 9216
      if (masksFlat.length < 4 * maskPlane || scoresFlat.length < 4) {
        return null;
      }

      final int promptM96X =
          (promptX * edgeSamMaskSize / edgeSamInputSize).round().clamp(0, edgeSamMaskSize - 1);
      final int promptM96Y =
          (promptY * edgeSamMaskSize / edgeSamInputSize).round().clamp(0, edgeSamMaskSize - 1);

      int bestIdx = -1;
      double bestRankScore = -1e9;
      double bestIoU = 0.0;

      // 從 EdgeSAM 的 4 個多粒度遮罩候選中，挑選涵蓋目標點、不溢流至視窗邊界且面積合理的完整拼圖塊遮罩
      for (int idx = 0; idx < 4; idx++) {
        final int baseOff = idx * maskPlane;
        if (masksFlat[baseOff + promptM96Y * edgeSamMaskSize + promptM96X] <= -0.35) {
          continue;
        }

        int fgCount = 0;
        int borderFg = 0;
        const int borderTotal = edgeSamMaskSize * 4 - 4;

        for (int y = 0; y < edgeSamMaskSize; y++) {
          final int rowOff = baseOff + y * edgeSamMaskSize;
          final bool isYBorder = (y == 0 || y == edgeSamMaskSize - 1);
          for (int x = 0; x < edgeSamMaskSize; x++) {
            if (masksFlat[rowOff + x] > 0.0) {
              fgCount++;
              if (isYBorder || x == 0 || x == edgeSamMaskSize - 1) {
                borderFg++;
              }
            }
          }
        }

        final double areaFrac = fgCount / maskPlane;
        final double borderTouch = borderFg / borderTotal;

        if (areaFrac < 0.02 || areaFrac > 0.74 || borderTouch > 0.24) {
          continue;
        }

        final double iouPred = scoresFlat[idx].clamp(0.0, 1.0);
        // 優先獎勵完整物件層級遮罩 (idx 0 或 2) 並嚴格懲罰邊界沾黏
        final double rankScore = iouPred - borderTouch * 2.2;
        if (rankScore > bestRankScore) {
          bestRankScore = rankScore;
          bestIdx = idx;
          bestIoU = iouPred;
        }
      }

      if (bestIdx < 0 || bestIoU < 0.45) {
        return null;
      }

      // 將選中的 96x96 遮罩機率轉為平滑 8-bit 灰階後雙線性放大回 ROI 真實尺寸再二值化，獲得極平滑的凹凸齒邊緣
      final int winOff = bestIdx * maskPlane;
      final probBytes96 = Uint8List(maskPlane);
      for (int i = 0; i < maskPlane; i++) {
        // Sigmoid 近似映射：logit 0.0 -> 128
        final double logit = masksFlat[winOff + i].clamp(-8.0, 8.0);
        final double prob = 1.0 / (1.0 + math.exp(-logit));
        probBytes96[i] = (prob * 255.0).round().clamp(0, 255);
      }

      final mat96 = cv.Mat.fromList(
        edgeSamMaskSize,
        edgeSamMaskSize,
        cv.MatType.CV_8UC1,
        probBytes96,
      );
      final upsampledRoi = cv.resize(
        mat96,
        (roiW, roiH),
        interpolation: cv.INTER_LINEAR,
      );
      mat96.dispose();

      final (_, binRoi) = cv.threshold(
        upsampledRoi,
        127,
        255,
        cv.THRESH_BINARY,
      );
      upsampledRoi.dispose();

      final fullMask = cv.Mat.zeros(frameH, frameW, cv.MatType.CV_8UC1);
      final dstRegion = fullMask.region(roiRect);
      binRoi.copyTo(dstRegion);
      dstRegion.dispose();
      binRoi.dispose();

      return EdgeSamMaskResult(
        fullFrameMask: fullMask,
        roiInFrame: roiRect,
        confidence: bestIoU,
      );
    } finally {
      cont384.dispose();
      _releaseOutputs(outputs);
      rgbTensor?.release();
      coordsTensor?.release();
      labelsTensor?.release();
    }
  }

  void disposeSync() {
    _isInitialized = false;
    _xfeatSession?.release();
    _xfeatSession = null;
    _dinov3Session?.release();
    _dinov3Session = null;
    _edgeSamSession?.release();
    _edgeSamSession = null;
    _runOptions?.release();
    _runOptions = null;
    _sessionOptions?.release();
    _sessionOptions = null;
  }

  static void _releaseOutputs(List<OrtValue?>? outputs) {
    if (outputs == null) return;
    for (final o in outputs) {
      o?.release();
    }
  }

  static int _roundToMultiple(int val, int mult, {required int minVal}) {
    final int rounded = ((val + mult ~/ 2) ~/ mult) * mult;
    return math.max(minVal, rounded);
  }

  static Float32List _toFloat32List(Object? raw) {
    if (raw == null) return Float32List(0);
    if (raw is Float32List) return Float32List.fromList(raw);
    if (raw is List) {
      final len = raw.length;
      final out = Float32List(len);
      for (int i = 0; i < len; i++) {
        out[i] = (raw[i] as num).toDouble();
      }
      return out;
    }
    return Float32List(0);
  }

  static List<int> _toIntList(Object? raw) {
    if (raw == null) return const [];
    if (raw is List) {
      return raw.map((e) => (e as num).toInt()).toList();
    }
    return const [];
  }

  static void _l2NormalizeSubrange(
    Float32List buf,
    int offset,
    int len, {
    double scale = 1.0,
  }) {
    double sumSq = 0.0;
    for (int i = 0; i < len; i++) {
      final double v = buf[offset + i];
      sumSq += v * v;
    }
    if (sumSq <= 1e-12) return;
    final double inv = scale / math.sqrt(sumSq);
    for (int i = 0; i < len; i++) {
      buf[offset + i] *= inv;
    }
  }
}
