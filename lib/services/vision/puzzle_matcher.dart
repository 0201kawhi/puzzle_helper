import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import '../../models/match_result.dart';
import '../../models/puzzle_project.dart';
import '../ai/ort_vision_engine.dart';
import 'piece_segmenter.dart';
import 'reference_mapper.dart';

/// 單張已建立雙神經網路索引的參考圖（可為全貌底圖或高解析局部特寫圖）
class _IndexedReferenceTarget {
  final String? tileId;
  final String label;
  final int originalWidth;
  final int originalHeight;
  final DetailTile? detailTile;

  /// 引擎一：XFeat 局部神經網路特徵點與 64 維單位描述子
  final XFeatKeypoints xfeatKeypoints;

  /// 引擎二：Meta DINOv3 ConvNeXt-Tiny 多尺度稠密語義特徵網格
  final DinoDenseGrid? dinoGrid;

  /// 供語義峰值局部精細色差與邊緣結構重排序使用的正規化 LAB 與 Sobel 圖
  final cv.Mat templateLab;
  final cv.Mat templateGrad;
  final double templateScaleFromOriginal;

  _IndexedReferenceTarget({
    required this.tileId,
    required this.label,
    required this.originalWidth,
    required this.originalHeight,
    required this.detailTile,
    required this.xfeatKeypoints,
    required this.dinoGrid,
    required this.templateLab,
    required this.templateGrad,
    required this.templateScaleFromOriginal,
  });

  void dispose() {
    templateLab.dispose();
    templateGrad.dispose();
  }
}

/// 次世代雙神經網路拼圖定位比對器
///
/// 結合：
/// 1. **階段一（XFeat 4向批次特徵網路 + USAC_MAGSAC 單應性驗證）**：
///    對具有線條、輪廓或插畫細節的拼圖塊，跨尺度、跨 360° 旋轉角與反光干擾毫秒級精確定位。
/// 2. **階段二（Meta DINOv3 ConvNeXt-Tiny 稠密語義網格 + 3x3 峰值抑制 + LAB 漸層微調）**：
///    對藍天、海面、草地、印象派筆觸等低紋理色塊，一次 Batch=4 推論同時比對全貌圖與局部高畫質圖，
///    並自動套用「直邊外框塊 / 角落雙直邊塊」幾何搜尋約束。
class PuzzleMatcher {
  final PuzzleProject project;
  final OrtVisionEngine aiEngine;

  _IndexedReferenceTarget? _overviewTarget;
  final List<_IndexedReferenceTarget> _detailTargets = [];
  bool _isInitialized = false;

  PuzzleMatcher(this.project, {required this.aiEngine});

  bool get isInitialized => _isInitialized;

  /// 建立全貌底圖與所有已對齊局部特寫圖的 XFeat + DINOv3 索引快取
  void initializeIndex() {
    dispose();
    if (!aiEngine.isInitialized) {
      throw StateError('OrtVisionEngine 尚未初始化，無法建立拼圖神經特徵索引');
    }

    _overviewTarget = _buildTargetIndex(
      imagePath: project.overviewImagePath,
      tileId: null,
      label: '全貌底圖',
      detailTile: null,
      xfeatMaxDim: 1152,
      xfeatTopK: 2560,
      dinoLongestSide: 576,
      templateMaxDim: 768,
    );

    for (final tile in project.detailTiles) {
      if (!tile.isAligned) continue;
      final indexed = _buildTargetIndex(
        imagePath: tile.imagePath,
        tileId: tile.id,
        label: tile.label,
        detailTile: tile,
        xfeatMaxDim: 1024,
        xfeatTopK: 2048,
        dinoLongestSide: 384,
        templateMaxDim: 640,
      );
      if (indexed != null) {
        _detailTargets.add(indexed);
      }
    }

    _isInitialized = _overviewTarget != null;
  }

  _IndexedReferenceTarget? _buildTargetIndex({
    required String imagePath,
    required String? tileId,
    required String label,
    required DetailTile? detailTile,
    required int xfeatMaxDim,
    required int xfeatTopK,
    required int dinoLongestSide,
    required int templateMaxDim,
  }) {
    final raw = cv.imread(imagePath);
    if (raw.isEmpty) {
      raw.dispose();
      return null;
    }

    try {
      final int origW = raw.cols;
      final int origH = raw.rows;
      final norm = ReferenceMapper.normalizeIlluminationAndColor(raw);

      try {
        final xfeat = aiEngine.extractXFeatSingle(
          norm.claheGray,
          maxDim: xfeatMaxDim,
          topK: xfeatTopK,
        );

        final dinoGrid = aiEngine.extractDinoDenseGrid(
          norm.normalizedBgr,
          targetLongestSide: dinoLongestSide,
        );

        final double maxDim = math.max(origW, origH).toDouble();
        final double tmplScale =
            maxDim > templateMaxDim ? templateMaxDim / maxDim : 1.0;
        final int tmplW = math.max(64, (origW * tmplScale).round());
        final int tmplH = math.max(64, (origH * tmplScale).round());

        final resizedLab = tmplScale < 0.999
            ? cv.resize(norm.labImage, (tmplW, tmplH))
            : norm.labImage.clone();
        final resizedGray = tmplScale < 0.999
            ? cv.resize(norm.claheGray, (tmplW, tmplH))
            : norm.claheGray.clone();
        final grad = ReferenceMapper.computeGradientMagnitude(resizedGray);
        resizedGray.dispose();

        return _IndexedReferenceTarget(
          tileId: tileId,
          label: label,
          originalWidth: origW,
          originalHeight: origH,
          detailTile: detailTile,
          xfeatKeypoints: xfeat,
          dinoGrid: dinoGrid,
          templateLab: resizedLab,
          templateGrad: grad,
          templateScaleFromOriginal: tmplScale,
        );
      } finally {
        norm.normalizedBgr.dispose();
        norm.claheGray.dispose();
        norm.labImage.dispose();
      }
    } finally {
      raw.dispose();
    }
  }

  /// 對分割出的目標拼圖塊執行 XFeat + DINOv3 雙神經引擎比對，回傳 Top-3 候選落點
  List<CandidateLocation> matchPiece(SegmentedTargetPatch targetPatch) {
    if (!_isInitialized || _overviewTarget == null) return const [];

    final rawCandidates = <CandidateLocation>[];
    final normPiece =
        ReferenceMapper.normalizeIlluminationAndColor(targetPatch.croppedBgr);

    // 依 minAreaRect 主軸將拼圖塊對齊正交方向（在相機座標系順時針旋轉 +principalAngleDeg）
    final double principalDeg = targetPatch.pieceInfo.principalAngleDeg;
    final alignedBgr = _rotateMatKeepSize(
      normPiece.normalizedBgr,
      -principalDeg,
      borderScalar: cv.Scalar(128, 128, 128, 0),
    );
    final alignedGray = _rotateMatKeepSize(
      normPiece.claheGray,
      -principalDeg,
      borderScalar: cv.Scalar.all(128),
    );
    final alignedLab = _rotateMatKeepSize(
      normPiece.labImage,
      -principalDeg,
      borderScalar: cv.Scalar(128, 128, 128, 0),
    );
    final alignedMask = _rotateMatKeepSize(
      targetPatch.erodedMask,
      -principalDeg,
      borderScalar: cv.Scalar.all(0),
    );

    try {
      final allTargets = <_IndexedReferenceTarget>[
        ..._detailTargets,
        _overviewTarget!,
      ];

      // =======================================================================
      // 階段一：XFeat 4向批次神經特徵匹配 + USAC_MAGSAC 單應性幾何驗證
      // =======================================================================
      final xfeatCandidates = _matchByXFeat4Way(
        alignedGray: alignedGray,
        alignedMask: alignedMask,
        pieceInfo: targetPatch.pieceInfo,
        targets: allTargets,
      );
      rawCandidates.addAll(xfeatCandidates);

      final bool hasStrongXFeatMatch = rawCandidates.isNotEmpty &&
          rawCandidates.first.confidence >= 0.80;

      // =======================================================================
      // 階段二：Meta DINOv3 稠密語義方向匹配 + 空間峰值抑制 + 精細 LAB/梯度重排序
      // =======================================================================
      if (!hasStrongXFeatMatch || rawCandidates.length < 3) {
        final dinoCandidates = _matchByDinoV3Dense(
          alignedBgr: alignedBgr,
          alignedLab: alignedLab,
          alignedMask: alignedMask,
          pieceInfo: targetPatch.pieceInfo,
          targets: allTargets,
          overviewTarget: _overviewTarget!,
        );
        rawCandidates.addAll(dinoCandidates);
      }

      return _selectTop3DistinctCandidates(rawCandidates);
    } finally {
      alignedBgr.dispose();
      alignedGray.dispose();
      alignedLab.dispose();
      alignedMask.dispose();
      normPiece.normalizedBgr.dispose();
      normPiece.claheGray.dispose();
      normPiece.labImage.dispose();
    }
  }

  /// 階段一：單次 Batch=4 XFeat 推論比對所有高解析局部圖與全貌底圖
  List<CandidateLocation> _matchByXFeat4Way({
    required cv.Mat alignedGray,
    required cv.Mat alignedMask,
    required DetectedPiece pieceInfo,
    required List<_IndexedReferenceTarget> targets,
  }) {
    final results = <CandidateLocation>[];
    final int ovW = _overviewTarget!.originalWidth;
    final int ovH = _overviewTarget!.originalHeight;

    final rotQueries = aiEngine.extractXFeat4Orientations(
      alignedGray: alignedGray,
      alignedMask: alignedMask,
      patchSize: 192,
      topK: 192,
    );

    const orthoAngles = [0, 90, 180, 270];
    final rotDims = <(double, double)>[
      (alignedGray.cols.toDouble(), alignedGray.rows.toDouble()),
      (alignedGray.rows.toDouble(), alignedGray.cols.toDouble()),
      (alignedGray.cols.toDouble(), alignedGray.rows.toDouble()),
      (alignedGray.rows.toDouble(), alignedGray.cols.toDouble()),
    ];

    for (int b = 0; b < rotQueries.length && b < 4; b++) {
      final qFeats = rotQueries[b];
      if (qFeats.count < 6) continue;

      final int orthoDeg = orthoAngles[b];
      final double baseCwDeg =
          _normalizeAngleDeg(pieceInfo.principalAngleDeg + orthoDeg);
      final (double rotW, double rotH) = rotDims[b];
      final double cxRot = rotW * 0.5;
      final double cyRot = rotH * 0.5;

      // 將相機畫面中的「向右單位向量 (+X)」投射至當前旋轉後的區塊座標系，以便經由 Homography 精確反推任意角度旋轉量
      final double radCw = baseCwDeg * math.pi / 180.0;
      final double camRightDxInRot = 24.0 * math.cos(radCw);
      final double camRightDyInRot = 24.0 * math.sin(radCw);

      for (final target in targets) {
        if (target.xfeatKeypoints.count < 12) continue;

        final matched = ReferenceMapper.matchXFeatMutualNN(
          query: qFeats,
          target: target.xfeatKeypoints,
          minCosineSim: 0.74,
          minMargin: 0.02,
        );
        if (matched.srcPts.length < 6) continue;

        final fit = ReferenceMapper.estimateHomographyMagsac(
          srcPts: matched.srcPts,
          dstPts: matched.dstPts,
          reprojThreshold: 4.5,
        );
        if (fit == null || fit.inliers < 5) continue;

        final centerOnTarget = _projectPoint(fit.h, cxRot, cyRot);
        final camRightOnTarget = _projectPoint(
          fit.h,
          cxRot + camRightDxInRot,
          cyRot + camRightDyInRot,
        );
        if (centerOnTarget == null || camRightOnTarget == null) continue;

        Offset? centerOnOv;
        Offset? camRightOnOv;
        if (target.detailTile != null) {
          centerOnOv = target.detailTile!.projectToOverviewPixel(
            centerOnTarget.dx,
            centerOnTarget.dy,
          );
          camRightOnOv = target.detailTile!.projectToOverviewPixel(
            camRightOnTarget.dx,
            camRightOnTarget.dy,
          );
        } else {
          centerOnOv = centerOnTarget;
          camRightOnOv = camRightOnTarget;
        }
        if (centerOnOv == null || camRightOnOv == null) continue;

        final double normX = centerOnOv.dx / ovW;
        final double normY = centerOnOv.dy / ovH;
        if (normX < -0.02 || normX > 1.02 || normY < -0.02 || normY > 1.02) {
          continue;
        }

        final double clampedX = normX.clamp(0.0, 1.0);
        final double clampedY = normY.clamp(0.0, 1.0);
        final double scalePx = (camRightOnOv - centerOnOv).distance / 24.0;
        if (!scalePx.isFinite || scalePx < 0.08 || scalePx > 12.0) continue;

        final double estW = (rotW * scalePx / ovW).clamp(0.025, 0.28);
        final double estH = (rotH * scalePx / ovH).clamp(0.025, 0.28);

        // 相機右方 (+X) 在全貌底圖上的指向角
        final double dxOv = camRightOnOv.dx - centerOnOv.dx;
        final double dyOv = camRightOnOv.dy - centerOnOv.dy;
        final double camRightInOvDeg =
            math.atan2(dyOv, dxOv) * 180.0 / math.pi;

        // 使用者需順時針轉動拼圖塊幾度，才能讓畫面對齊全貌底圖正上方
        final double cwRotDeg = _normalizeAngleDeg(camRightInOvDeg);
        // 全貌底圖「正上方 (-90°)」對應在目前相機畫面上的指向角
        final double upArrowDeg = _normalizeAngleDeg(-90.0 - camRightInOvDeg);

        // 若為直邊外框塊或角落塊，驗證落點是否符合四邊外框幾何約束
        final bool passesEdgePrior = _satisfiesEdgeConstraintOnOverview(
          edgeType: pieceInfo.edgeType,
          flatNormalsInCameraDeg: pieceInfo.flatEdgeNormalAnglesDeg,
          appliedClockwiseRotDeg: cwRotDeg,
          normX: clampedX,
          normY: clampedY,
        );
        if (!passesEdgePrior && fit.inliers < 14) {
          continue;
        }

        double conf = (0.58 + (fit.inliers / 20.0) * 0.41).clamp(0.58, 0.99);
        if (passesEdgePrior &&
            (pieceInfo.edgeType == PieceEdgeType.border ||
                pieceInfo.edgeType == PieceEdgeType.corner)) {
          conf = (conf + 0.04).clamp(0.58, 0.99);
        }

        results.add(
          CandidateLocation(
            rank: 1,
            overviewCenterNormalized: Offset(clampedX, clampedY),
            overviewSizeNormalized: Size(estW, estH),
            upArrowAngleInCameraDeg: upArrowDeg,
            requiredClockwiseRotationDeg: cwRotDeg,
            confidence: conf,
            engineUsed: 'XFeat 神經特徵 (${fit.inliers} 內點)',
            matchedTileId: target.tileId,
            matchedTileLabel: target.label,
          ),
        );
      }
    }

    return results;
  }

  /// 階段二：Meta DINOv3 ConvNeXt-Tiny 稠密語義搜尋 + 空間峰值抑制 + 局部 LAB/結構微調
  List<CandidateLocation> _matchByDinoV3Dense({
    required cv.Mat alignedBgr,
    required cv.Mat alignedLab,
    required cv.Mat alignedMask,
    required DetectedPiece pieceInfo,
    required List<_IndexedReferenceTarget> targets,
    required _IndexedReferenceTarget overviewTarget,
  }) {
    final pieceDescs = aiEngine.extractDinoPiece4Orientations(
      alignedBgr: alignedBgr,
      alignedLab: alignedLab,
      alignedMask: alignedMask,
    );
    if (pieceDescs.isEmpty) return const [];

    try {
      final int ovW = overviewTarget.originalWidth;
      final int ovH = overviewTarget.originalHeight;
      final candidates = <CandidateLocation>[];

      // 準備每個旋轉方向對應的 32x32 Sobel 梯度圖供局部微調重排序
      final pieceGrads32 = <cv.Mat>[];
      for (final d in pieceDescs) {
        final ch = cv.split(d.labPatch32);
        final lGray = ch[0];
        pieceGrads32.add(ReferenceMapper.computeGradientMagnitude(lGray));
        lGray.dispose();
        ch[1].dispose();
        ch[2].dispose();
        ch.dispose();
      }

      try {
        for (final target in targets) {
          final grid = target.dinoGrid;
          if (grid == null || grid.gridH < 4 || grid.gridW < 4) continue;

          // 全貌圖搜尋尺度跨距 (span=1, 2, 3 格涵蓋 1500 片至 100 片拼圖)；局部放大特寫圖跨距較大 (span=2, 3, 4)
          final List<int> spans =
              target.detailTile == null ? const [1, 2, 3] : const [2, 3, 4];

          final rawProposals = <_DinoPeakProposal>[];

          for (int rIdx = 0; rIdx < pieceDescs.length; rIdx++) {
            final pDesc = pieceDescs[rIdx];
            final double targetRelRot =
                target.detailTile?.relativeRotationDeg ?? 0.0;
            final double totalCwToOverviewDeg = _normalizeAngleDeg(
              pieceInfo.principalAngleDeg + pDesc.orthoAngleDeg + targetRelRot,
            );

            // 若對全貌圖搜尋且為直邊/角落塊，預先計算允許的正規化搜尋框以加速並排除內部誤判
            final allowedNormRois = _computeAllowedOverviewNormRois(
              edgeType: pieceInfo.edgeType,
              flatNormalsInCameraDeg: pieceInfo.flatEdgeNormalAnglesDeg,
              appliedClockwiseRotDeg: totalCwToOverviewDeg,
            );
            if (allowedNormRois.isEmpty) continue;

            final Float32List q2x2 = pDesc.directional2x2;
            final Float32List qCore = pDesc.core1x1;
            final Float32List gFeats = grid.features;
            final int gh = grid.gridH;
            final int gw = grid.gridW;
            const int cDim = DinoDenseGrid.channels; // 288

            for (final span in spans) {
              if (gh <= span || gw <= span) continue;

              for (int gy = 0; gy < gh - span; gy++) {
                final double centerNormOnTargetY =
                    (gy + span * 0.5 + 0.5) / gh;

                for (int gx = 0; gx < gw - span; gx++) {
                  final double centerNormOnTargetX =
                      (gx + span * 0.5 + 0.5) / gw;

                  // 檢查落在全貌圖上的座標是否在直邊約束範圍內
                  double ovNormX = centerNormOnTargetX;
                  double ovNormY = centerNormOnTargetY;
                  if (target.detailTile != null) {
                    final proj = target.detailTile!.projectToOverviewPixel(
                      centerNormOnTargetX * target.originalWidth,
                      centerNormOnTargetY * target.originalHeight,
                    );
                    if (proj == null) continue;
                    ovNormX = proj.dx / ovW;
                    ovNormY = proj.dy / ovH;
                    if (ovNormX < 0.0 ||
                        ovNormX > 1.0 ||
                        ovNormY < 0.0 ||
                        ovNormY > 1.0) {
                      continue;
                    }
                  }

                  bool inAllowed = false;
                  for (final roi in allowedNormRois) {
                    if (roi.contains(Offset(ovNormX, ovNormY))) {
                      inAllowed = true;
                      break;
                    }
                  }
                  if (!inAllowed) continue;

                  // 計算消除背景均值偏差後的 2x2 零均值方向語義相關性 (ZNCC) + 中心核心語義內積
                  final int off00 = (gy * gw + gx) * cDim;
                  final int off01 = (gy * gw + (gx + span)) * cDim;
                  final int off10 = ((gy + span) * gw + gx) * cDim;
                  final int off11 = ((gy + span) * gw + (gx + span)) * cDim;

                  double dot2x2 = 0.0;
                  double sumVecNormSq = 0.0;
                  for (int c = 0; c < cDim; c++) {
                    final double w00 = gFeats[off00 + c];
                    final double w01 = gFeats[off01 + c];
                    final double w10 = gFeats[off10 + c];
                    final double w11 = gFeats[off11 + c];
                    dot2x2 += q2x2[c] * w00 +
                        q2x2[cDim + c] * w01 +
                        q2x2[2 * cDim + c] * w10 +
                        q2x2[3 * cDim + c] * w11;
                    final double s4 = w00 + w01 + w10 + w11;
                    sumVecNormSq += s4 * s4;
                  }
                  // 視窗內 4 象限去均值後的變異總和 = sum(||w_k||^2) - 0.25 * ||sum(w_k)||^2 = 4.0 - 0.25 * sumVecNormSq
                  final double winCenteredNorm =
                      math.sqrt(math.max(0.025, 4.0 - 0.25 * sumVecNormSq));
                  final double dirSim =
                      (dot2x2 / winCenteredNorm).clamp(-1.0, 1.0);

                  final int midY = gy + (span >> 1);
                  final int midX = gx + (span >> 1);
                  final int offMid = (midY * gw + midX) * cDim;
                  double dotCore = 0.0;
                  for (int c = 0; c < cDim; c++) {
                    dotCore += qCore[c] * gFeats[offMid + c];
                  }
                  if (dotCore < 0.45) continue;

                  // 轉換 dirSim [-1, 1] 至 [0, 1] 區間並與全域語義核心特徵融合
                  final double semanticSim =
                      0.56 * ((dirSim + 1.0) * 0.5) + 0.44 * dotCore;
                  if (semanticSim < 0.48) continue;
                  rawProposals.add(
                    _DinoPeakProposal(
                      semanticSim: semanticSim,
                      rotIdx: rIdx,
                      gy: gy,
                      gx: gx,
                      span: span,
                      totalCwDeg: totalCwToOverviewDeg,
                    ),
                  );
                }
              }
            }
          }

          if (rawProposals.isEmpty) continue;
          rawProposals.sort((a, b) => b.semanticSim.compareTo(a.semanticSim));

          // 3x3 網格局部非極大值抑制 (Spatial Peak NMS)，避免單一平滑色塊佔滿所有候選名額
          final distinctPeaks = <_DinoPeakProposal>[];
          for (final prop in rawProposals) {
            bool suppressed = false;
            for (final kept in distinctPeaks) {
              if (kept.rotIdx == prop.rotIdx &&
                  (kept.gy - prop.gy).abs() <= 2 &&
                  (kept.gx - prop.gx).abs() <= 2) {
                suppressed = true;
                break;
              }
            }
            if (!suppressed) {
              distinctPeaks.add(prop);
              if (distinctPeaks.length >= 18) break;
            }
          }

          // 對前 18 個獨立 DINOv3 語義峰值進行局部 LAB 色差 + Sobel 邊緣結構微調重排序
          final int tmplW = target.templateLab.cols;
          final int tmplH = target.templateLab.rows;

          for (final peak in distinctPeaks) {
            final pDesc = pieceDescs[peak.rotIdx];
            final pGrad32 = pieceGrads32[peak.rotIdx];

            final double baseNormX =
                (peak.gx + peak.span * 0.5 + 0.5) / grid.gridW;
            final double baseNormY =
                (peak.gy + peak.span * 0.5 + 0.5) / grid.gridH;
            final double patchFracW =
                ((peak.span + 1.0) / grid.gridW).clamp(0.035, 0.30);
            final double patchFracH =
                ((peak.span + 1.0) / grid.gridH).clamp(0.035, 0.30);

            final int winW = math.max(16, (tmplW * patchFracW).round());
            final int winH = math.max(16, (tmplH * patchFracH).round());
            final int stepPx = math.max(3, (math.min(winW, winH) * 0.22).round());

            final int centerTmplX = (baseNormX * tmplW).round();
            final int centerTmplY = (baseNormY * tmplH).round();

            double bestPeakHybrid = -1e9;
            int bestTx = centerTmplX;
            int bestTy = centerTmplY;

            for (int oy = -1; oy <= 1; oy++) {
              for (int ox = -1; ox <= 1; ox++) {
                final int tx = (centerTmplX + ox * stepPx)
                    .clamp(winW ~/ 2 + 1, math.max(winW ~/ 2 + 1, tmplW - winW ~/ 2 - 1));
                final int ty = (centerTmplY + oy * stepPx)
                    .clamp(winH ~/ 2 + 1, math.max(winH ~/ 2 + 1, tmplH - winH ~/ 2 - 1));

                final rx = (tx - winW ~/ 2).clamp(0, tmplW - 2);
                final ry = (ty - winH ~/ 2).clamp(0, tmplH - 2);
                final rw = winW.clamp(2, tmplW - rx);
                final rh = winH.clamp(2, tmplH - ry);
                final subRect = cv.Rect(rx, ry, rw, rh);

                final subLab = target.templateLab.region(subRect);
                final subGrad = target.templateGrad.region(subRect);
                final candLab32 = cv.resize(subLab, (32, 32));
                final candGrad32 = cv.resize(subGrad, (32, 32));
                subLab.dispose();
                subGrad.dispose();

                final double colorStructScore = _computeMaskedLabGradSimilarity(
                  candLab32: candLab32,
                  candGrad32: candGrad32,
                  pieceLab32: pDesc.labPatch32,
                  pieceGrad32: pGrad32,
                  mask32: pDesc.maskPatch32,
                );
                candLab32.dispose();
                candGrad32.dispose();

                final double hybrid =
                    0.66 * peak.semanticSim + 0.34 * colorStructScore;
                if (hybrid > bestPeakHybrid) {
                  bestPeakHybrid = hybrid;
                  bestTx = tx;
                  bestTy = ty;
                }
              }
            }

            if (bestPeakHybrid < 0.35) continue;

            final double hitTargetPxX =
                bestTx / target.templateScaleFromOriginal;
            final double hitTargetPxY =
                bestTy / target.templateScaleFromOriginal;

            double ovNormX;
            double ovNormY;
            double ovNormW;
            double ovNormH;

            if (target.detailTile != null) {
              final centerOv = target.detailTile!
                  .projectToOverviewPixel(hitTargetPxX, hitTargetPxY);
              final rightOv = target.detailTile!.projectToOverviewPixel(
                hitTargetPxX + (winW / target.templateScaleFromOriginal) * 0.5,
                hitTargetPxY,
              );
              if (centerOv == null || rightOv == null) continue;
              ovNormX = (centerOv.dx / ovW).clamp(0.0, 1.0);
              ovNormY = (centerOv.dy / ovH).clamp(0.0, 1.0);
              final double halfSpanOv = (rightOv - centerOv).distance;
              ovNormW = (halfSpanOv * 2.0 / ovW).clamp(0.025, 0.25);
              ovNormH = (halfSpanOv * 2.0 / ovH).clamp(0.025, 0.25);
            } else {
              ovNormX = (hitTargetPxX / ovW).clamp(0.0, 1.0);
              ovNormY = (hitTargetPxY / ovH).clamp(0.0, 1.0);
              ovNormW = (winW / tmplW).clamp(0.025, 0.25);
              ovNormH = (winH / tmplH).clamp(0.025, 0.25);
            }

            final double upArrowDeg =
                _normalizeAngleDeg(-90.0 - peak.totalCwDeg);
            final String edgeBadge = pieceInfo.edgeType == PieceEdgeType.border ||
                    pieceInfo.edgeType == PieceEdgeType.corner
                ? ' + ${pieceInfo.edgeType.displayName}鎖定'
                : '';

            candidates.add(
              CandidateLocation(
                rank: 1,
                overviewCenterNormalized: Offset(ovNormX, ovNormY),
                overviewSizeNormalized: Size(ovNormW, ovNormH),
                upArrowAngleInCameraDeg: upArrowDeg,
                requiredClockwiseRotationDeg: peak.totalCwDeg,
                confidence: bestPeakHybrid.clamp(0.30, 0.96),
                engineUsed: 'DINOv3 語義引擎$edgeBadge',
                matchedTileId: target.tileId,
                matchedTileLabel: target.label,
              ),
            );
          }
        }

        return candidates;
      } finally {
        for (final g in pieceGrads32) {
          g.dispose();
        }
      }
    } finally {
      for (final d in pieceDescs) {
        d.dispose();
      }
    }
  }

  /// 在 32x32 遮罩有效區域上計算抗色偏 LAB 相似度與 Sobel 邊緣結構相似度
  static double _computeMaskedLabGradSimilarity({
    required cv.Mat candLab32,
    required cv.Mat candGrad32,
    required cv.Mat pieceLab32,
    required cv.Mat pieceGrad32,
    required cv.Mat mask32,
  }) {
    final Uint8List cLab = candLab32.data;
    final Uint8List pLab = pieceLab32.data;
    final Uint8List cGrad = candGrad32.data;
    final Uint8List pGrad = pieceGrad32.data;
    final Uint8List mBytes = mask32.data;

    int validCount = 0;
    double sumDiffL = 0.0;
    double sumDiffAB = 0.0;
    double sumDiffGrad = 0.0;

    for (int i = 0; i < 1024; i++) {
      if (mBytes[i] < 128) continue;
      validCount++;
      final int idx3 = i * 3;
      sumDiffL += (cLab[idx3] - pLab[idx3]).abs();
      sumDiffAB += ((cLab[idx3 + 1] - pLab[idx3 + 1]).abs() +
              (cLab[idx3 + 2] - pLab[idx3 + 2]).abs()) *
          0.5;
      sumDiffGrad += (cGrad[i] - pGrad[i]).abs();
    }

    if (validCount == 0) return 0.0;
    final double normL = (sumDiffL / validCount) / 72.0;
    final double normAB = (sumDiffAB / validCount) / 34.0;
    final double normGrad = (sumDiffGrad / validCount) / 65.0;

    final double colorSim =
        (1.0 - (0.35 * normL + 0.65 * normAB)).clamp(0.0, 1.0);
    final double gradSim = (1.0 - normGrad).clamp(0.0, 1.0);
    return 0.72 * colorSim + 0.28 * gradSim;
  }

  /// 根據直邊塊或角落塊旋轉後的法線朝向，回傳在全貌底圖上允許的正規化搜尋區間
  static List<Rect> _computeAllowedOverviewNormRois({
    required PieceEdgeType edgeType,
    required List<double> flatNormalsInCameraDeg,
    required double appliedClockwiseRotDeg,
  }) {
    const fullNorm = Rect.fromLTWH(0.0, 0.0, 1.0, 1.0);
    if (edgeType == PieceEdgeType.interior ||
        edgeType == PieceEdgeType.coreFallback ||
        flatNormalsInCameraDeg.isEmpty) {
      return const [fullNorm];
    }

    const double margin = 0.145;
    final rotatedNormals = flatNormalsInCameraDeg
        .map((a) => _normalizeAngleDeg(a + appliedClockwiseRotDeg))
        .toList();

    bool hasTop = false;
    bool hasRight = false;
    bool hasBottom = false;
    bool hasLeft = false;

    for (final deg in rotatedNormals) {
      if (_angleDistanceDeg(deg, -90.0) < 35.0) hasTop = true;
      if (_angleDistanceDeg(deg, 0.0) < 35.0) hasRight = true;
      if (_angleDistanceDeg(deg, 90.0) < 35.0) hasBottom = true;
      if (_angleDistanceDeg(deg, 180.0) < 35.0) hasLeft = true;
    }

    if (edgeType == PieceEdgeType.corner) {
      if (hasTop && hasLeft) {
        return const [Rect.fromLTWH(0.0, 0.0, margin, margin)];
      } else if (hasTop && hasRight) {
        return const [Rect.fromLTWH(1.0 - margin, 0.0, margin, margin)];
      } else if (hasBottom && hasRight) {
        return const [
          Rect.fromLTWH(1.0 - margin, 1.0 - margin, margin, margin)
        ];
      } else if (hasBottom && hasLeft) {
        return const [Rect.fromLTWH(0.0, 1.0 - margin, margin, margin)];
      }
      return const [];
    }

    if (edgeType == PieceEdgeType.border) {
      if (hasTop) {
        return const [Rect.fromLTWH(0.0, 0.0, 1.0, margin)];
      } else if (hasBottom) {
        return const [Rect.fromLTWH(0.0, 1.0 - margin, 1.0, margin)];
      } else if (hasLeft) {
        return const [Rect.fromLTWH(0.0, 0.0, margin, 1.0)];
      } else if (hasRight) {
        return const [Rect.fromLTWH(1.0 - margin, 0.0, margin, 1.0)];
      }
      return const [];
    }

    return const [fullNorm];
  }

  static bool _satisfiesEdgeConstraintOnOverview({
    required PieceEdgeType edgeType,
    required List<double> flatNormalsInCameraDeg,
    required double appliedClockwiseRotDeg,
    required double normX,
    required double normY,
  }) {
    final allowed = _computeAllowedOverviewNormRois(
      edgeType: edgeType,
      flatNormalsInCameraDeg: flatNormalsInCameraDeg,
      appliedClockwiseRotDeg: appliedClockwiseRotDeg,
    );
    for (final r in allowed) {
      if (r.contains(Offset(normX, normY))) return true;
    }
    return false;
  }

  /// 非極大值抑制 (NMS) 選出前 3 名不重疊的最佳候選落點
  List<CandidateLocation> _selectTop3DistinctCandidates(
    List<CandidateLocation> raw,
  ) {
    if (raw.isEmpty) return const [];
    final sorted = List<CandidateLocation>.from(raw)
      ..sort((a, b) => b.confidence.compareTo(a.confidence));

    final selected = <CandidateLocation>[];
    const double minSeparationNorm = 0.065;

    for (final cand in sorted) {
      bool tooClose = false;
      for (final existing in selected) {
        final double dist = (cand.overviewCenterNormalized -
                existing.overviewCenterNormalized)
            .distance;
        if (dist < minSeparationNorm) {
          tooClose = true;
          break;
        }
      }
      if (!tooClose) {
        selected.add(
          CandidateLocation(
            rank: selected.length + 1,
            overviewCenterNormalized: cand.overviewCenterNormalized,
            overviewSizeNormalized: cand.overviewSizeNormalized,
            upArrowAngleInCameraDeg: cand.upArrowAngleInCameraDeg,
            requiredClockwiseRotationDeg: cand.requiredClockwiseRotationDeg,
            confidence: cand.confidence,
            engineUsed: cand.engineUsed,
            matchedTileId: cand.matchedTileId,
            matchedTileLabel: cand.matchedTileLabel,
          ),
        );
        if (selected.length >= 3) break;
      }
    }
    return selected;
  }

  static Offset? _projectPoint(List<double> h, double x, double y) {
    final double denom = h[6] * x + h[7] * y + h[8];
    if (denom.abs() < 1e-9) return null;
    return Offset(
      (h[0] * x + h[1] * y + h[2]) / denom,
      (h[3] * x + h[4] * y + h[5]) / denom,
    );
  }

  static cv.Mat _rotateMatKeepSize(
    cv.Mat src,
    double angleDeg, {
    required cv.Scalar borderScalar,
  }) {
    if (angleDeg.abs() < 1.0) return src.clone();
    final center = cv.Point2f(src.cols * 0.5, src.rows * 0.5);
    final rotMat = cv.getRotationMatrix2D(center, angleDeg, 1.0);
    final dst = cv.warpAffine(
      src,
      rotMat,
      (src.cols, src.rows),
      borderValue: borderScalar,
    );
    rotMat.dispose();
    return dst;
  }

  static double _normalizeAngleDeg(double deg) {
    double a = deg % 360.0;
    if (a > 180.0) a -= 360.0;
    if (a <= -180.0) a += 360.0;
    return a;
  }

  static double _angleDistanceDeg(double a, double b) {
    final double diff = (a - b).abs() % 360.0;
    return diff > 180.0 ? 360.0 - diff : diff;
  }

  void dispose() {
    _overviewTarget?.dispose();
    _overviewTarget = null;
    for (final t in _detailTargets) {
      t.dispose();
    }
    _detailTargets.clear();
    _isInitialized = false;
  }
}

class _DinoPeakProposal {
  final double semanticSim;
  final int rotIdx;
  final int gy;
  final int gx;
  final int span;
  final double totalCwDeg;

  const _DinoPeakProposal({
    required this.semanticSim,
    required this.rotIdx,
    required this.gy,
    required this.gx,
    required this.span,
    required this.totalCwDeg,
  });
}
