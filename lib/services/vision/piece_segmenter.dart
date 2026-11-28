import 'dart:math' as math;
import 'dart:ui';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import '../../models/match_result.dart';
import '../ai/ort_vision_engine.dart';

/// 單塊目標拼圖分割結果（包含裁切後的影像與內縮去背遮罩）
class SegmentedTargetPatch {
  final DetectedPiece pieceInfo;

  /// 裁切出的拼圖塊局部 BGR 影像 (由呼叫端負責 dispose)
  final cv.Mat croppedBgr;

  /// 向內侵蝕後的拼圖塊二值遮罩 (uint8, 255=拼圖內部有效圖案, 0=桌面背景與邊緣陰影)
  final cv.Mat erodedMask;

  const SegmentedTargetPatch({
    required this.pieceInfo,
    required this.croppedBgr,
    required this.erodedMask,
  });

  void dispose() {
    croppedBgr.dispose();
    erodedMask.dispose();
  }
}

/// 混合式 EdgeSAM 提示分割網路 + 多片候選輪廓偵測與直邊幾何分析器
///
/// 1. 透過快速色彩+邊緣掃描標記出鏡頭中所有散落的候選拼圖塊（供使用者點擊切換）。
/// 2. 針對目前鎖定的目標點 [targetPointNormalized]，優先啟動 **EdgeSAM (RepViT-m1)**
///    提示分割神經網路，在複雜木紋、切割墊格線、雜亂桌面上零樣本精準切出目標拼圖塊凹凸齒輪廓！
/// 3. 自動分析輪廓四邊是否含「直邊（邊框塊）」或「雙直邊（角落塊）」，並建立內縮遮罩排除邊緣陰影。
class PieceSegmenter {
  static ({
    List<DetectedPiece> allPieces,
    SegmentedTargetPatch targetPatch,
  }) segmentFrame({
    required cv.Mat frameBgr,
    Offset targetPointNormalized = const Offset(0.5, 0.5),
    OrtVisionEngine? aiEngine,
  }) {
    final int frameW = frameBgr.cols;
    final int frameH = frameBgr.rows;
    final double frameArea = (frameW * frameH).toDouble();

    // 1. 快速掃描全畫面其他散落拼圖塊（供 AR 畫面呈現多片可點擊外框）
    final classical = _scanClassicalCandidateContours(
      frameBgr: frameBgr,
      frameW: frameW,
      frameH: frameH,
      frameArea: frameArea,
    );

    final detectedPieces = classical.pieces;
    final classicalContours = classical.contours;
    final validContourIndices = classical.validIndices;

    try {
      // 2. 優先使用 EdgeSAM 神經網路針對鎖定準星/點擊座標執行高精度提示去背分割
      if (aiEngine != null && aiEngine.isInitialized) {
        final samResult = aiEngine.segmentPieceAtPoint(
          frameBgr: frameBgr,
          targetNormX: targetPointNormalized.dx,
          targetNormY: targetPointNormalized.dy,
        );

        if (samResult != null) {
          try {
            final samSegmented = _extractActivePatchFromSamMask(
              frameBgr: frameBgr,
              samFullMask: samResult.fullFrameMask,
              targetPointNormalized: targetPointNormalized,
              existingPieces: detectedPieces,
            );
            if (samSegmented != null) {
              return samSegmented;
            }
          } finally {
            samResult.fullFrameMask.dispose();
          }
        }
      }

      // 3. 次選：若未載入神經網路或目標處無明顯物件，使用傳統輪廓中距離目標點最近的拼圖塊
      if (detectedPieces.isNotEmpty) {
        int bestIdx = 0;
        double minDist = double.infinity;
        for (int i = 0; i < detectedPieces.length; i++) {
          final double d =
              (detectedPieces[i].centerNormalized - targetPointNormalized)
                  .distance;
          if (d < minDist) {
            minDist = d;
            bestIdx = i;
          }
        }

        final updatedList = <DetectedPiece>[];
        for (int i = 0; i < detectedPieces.length; i++) {
          updatedList.add(
            detectedPieces[i].copyWith(isLockedTarget: i == bestIdx),
          );
        }

        final activePiece = updatedList[bestIdx];
        final targetContour = classicalContours[validContourIndices[bestIdx]];
        final rect = cv.boundingRect(targetContour);

        final roiRect = cv.Rect(
          rect.x.clamp(0, frameW - 2),
          rect.y.clamp(0, frameH - 2),
          rect.width.clamp(2, frameW - rect.x),
          rect.height.clamp(2, frameH - rect.y),
        );

        final fullPieceMask = cv.Mat.zeros(frameH, frameW, cv.MatType.CV_8UC1);
        cv.drawContours(
          fullPieceMask,
          classicalContours,
          validContourIndices[bestIdx],
          cv.Scalar.all(255),
          thickness: -1,
        );

        final croppedBgr = frameBgr.region(roiRect).clone();
        final croppedMask = fullPieceMask.region(roiRect).clone();
        fullPieceMask.dispose();

        final erodedMask = _buildErodedMask(croppedMask, roiRect.width, roiRect.height);
        croppedMask.dispose();

        return (
          allPieces: updatedList,
          targetPatch: SegmentedTargetPatch(
            pieceInfo: activePiece,
            croppedBgr: croppedBgr,
            erodedMask: erodedMask,
          ),
        );
      }
    } finally {
      classicalContours.dispose();
    }

    // 4. 終極保底：擷取準星中央圓形核心圖案
    return _buildCircularCoreFallback(
      frameBgr: frameBgr,
      frameW: frameW,
      frameH: frameH,
      targetPointNormalized: targetPointNormalized,
    );
  }

  /// 從 EdgeSAM 輸出的全畫面遮罩提取最靠近目標點的完整拼圖輪廓、幾何直邊分類與內縮遮罩
  static ({
    List<DetectedPiece> allPieces,
    SegmentedTargetPatch targetPatch,
  })? _extractActivePatchFromSamMask({
    required cv.Mat frameBgr,
    required cv.Mat samFullMask,
    required Offset targetPointNormalized,
    required List<DetectedPiece> existingPieces,
  }) {
    final int frameW = frameBgr.cols;
    final int frameH = frameBgr.rows;
    final double frameArea = (frameW * frameH).toDouble();

    final closeK = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5));
    final smoothedMask = cv.morphologyEx(samFullMask, cv.MORPH_CLOSE, closeK);
    closeK.dispose();

    final (samContours, samHierarchy) = cv.findContours(
      smoothedMask,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_SIMPLE,
    );
    samHierarchy.dispose();
    smoothedMask.dispose();

    try {
      if (samContours.isEmpty) return null;

      final double targetPxX = targetPointNormalized.dx * frameW;
      final double targetPxY = targetPointNormalized.dy * frameH;
      final double minArea = frameArea * 0.004;
      final double maxArea = frameArea * 0.65;

      int chosenIdx = -1;
      double bestScore = -1e9;

      for (int i = 0; i < samContours.length; i++) {
        final c = samContours[i];
        final double area = cv.contourArea(c);
        if (area < minArea || area > maxArea) continue;

        final rect = cv.boundingRect(c);
        final double aspect =
            rect.width / math.max(1.0, rect.height.toDouble());
        if (aspect < 0.30 || aspect > 3.3) continue;

        final double signedDist = cv.pointPolygonTest(
          c,
          cv.Point2f(targetPxX, targetPxY),
          true,
        );
        // 優先選擇包覆點擊點 (signedDist >= 0) 且面積適中的主輪廓
        final double score = (signedDist >= -6.0 ? 1000.0 : signedDist) +
            math.sqrt(area) * 0.5;
        if (score > bestScore) {
          bestScore = score;
          chosenIdx = i;
        }
      }

      if (chosenIdx < 0) return null;

      final contour = samContours[chosenIdx];
      final rect = cv.boundingRect(contour);
      final rotRect = cv.minAreaRect(contour);

      final centerNorm = Offset(
        (rotRect.center.x / frameW).clamp(0.0, 1.0),
        (rotRect.center.y / frameH).clamp(0.0, 1.0),
      );
      final bboxNorm = Rect.fromLTWH(
        (rect.x / frameW).clamp(0.0, 1.0),
        (rect.y / frameH).clamp(0.0, 1.0),
        (rect.width / frameW).clamp(0.01, 1.0),
        (rect.height / frameH).clamp(0.01, 1.0),
      );

      final double peri = cv.arcLength(contour, true);
      final approx = cv.approxPolyDP(contour, 0.009 * peri, true);
      final polyNorm = <Offset>[];
      for (int j = 0; j < approx.length; j++) {
        final pt = approx[j];
        polyNorm.add(Offset(pt.x / frameW, pt.y / frameH));
      }
      approx.dispose();

      final edgeAnalysis = _analyzeContourEdges(contour, rotRect);

      // 合併多片偵測清單：移除與 EdgeSAM 主目標重疊的粗糙傳統輪廓，保留其餘散落拼圖塊供點擊切換
      final mergedPieces = <DetectedPiece>[];
      int nextId = 1;
      for (final p in existingPieces) {
        final double centerDist = (p.centerNormalized - centerNorm).distance;
        final Rect inter = p.boundingBoxNormalized.intersect(bboxNorm);
        final bool overlapsActive = centerDist < 0.085 ||
            (inter.width > 0 &&
                inter.height > 0 &&
                (inter.width * inter.height) >
                    0.35 *
                        (p.boundingBoxNormalized.width *
                            p.boundingBoxNormalized.height));
        if (!overlapsActive) {
          mergedPieces.add(
            DetectedPiece(
              id: nextId++,
              boundingBoxNormalized: p.boundingBoxNormalized,
              centerNormalized: p.centerNormalized,
              contourPointsNormalized: p.contourPointsNormalized,
              principalAngleDeg: p.principalAngleDeg,
              edgeType: p.edgeType,
              flatEdgeNormalAnglesDeg: p.flatEdgeNormalAnglesDeg,
              isLockedTarget: false,
            ),
          );
        }
      }

      final int activeId = nextId;
      final activePiece = DetectedPiece(
        id: activeId,
        boundingBoxNormalized: bboxNorm,
        centerNormalized: centerNorm,
        contourPointsNormalized: polyNorm,
        principalAngleDeg: rotRect.angle,
        edgeType: edgeAnalysis.edgeType,
        flatEdgeNormalAnglesDeg: edgeAnalysis.flatNormalsDeg,
        isLockedTarget: true,
      );
      mergedPieces.add(activePiece);

      final roiRect = cv.Rect(
        rect.x.clamp(0, frameW - 2),
        rect.y.clamp(0, frameH - 2),
        rect.width.clamp(2, frameW - rect.x),
        rect.height.clamp(2, frameH - rect.y),
      );

      final cleanFullMask = cv.Mat.zeros(frameH, frameW, cv.MatType.CV_8UC1);
      cv.drawContours(
        cleanFullMask,
        samContours,
        chosenIdx,
        cv.Scalar.all(255),
        thickness: -1,
      );

      final croppedBgr = frameBgr.region(roiRect).clone();
      final croppedMask = cleanFullMask.region(roiRect).clone();
      cleanFullMask.dispose();

      final erodedMask = _buildErodedMask(croppedMask, roiRect.width, roiRect.height);
      croppedMask.dispose();

      return (
        allPieces: mergedPieces,
        targetPatch: SegmentedTargetPatch(
          pieceInfo: activePiece,
          croppedBgr: croppedBgr,
          erodedMask: erodedMask,
        ),
      );
    } finally {
      samContours.dispose();
    }
  }

  /// 快速掃描全畫面所有散落拼圖塊候選輪廓
  static ({
    List<DetectedPiece> pieces,
    cv.Contours contours,
    List<int> validIndices,
  }) _scanClassicalCandidateContours({
    required cv.Mat frameBgr,
    required int frameW,
    required int frameH,
    required double frameArea,
  }) {
    final lab = cv.cvtColor(frameBgr, cv.COLOR_BGR2Lab);
    final gray = cv.cvtColor(frameBgr, cv.COLOR_BGR2GRAY);

    final bgMask = cv.Mat.zeros(frameH, frameW, cv.MatType.CV_8UC1);
    final int marginX = math.max(8, (frameW * 0.08).round());
    final int marginY = math.max(8, (frameH * 0.08).round());

    cv.rectangle(
      bgMask,
      cv.Rect(0, 0, frameW, frameH),
      cv.Scalar.all(255),
      thickness: -1,
    );
    cv.rectangle(
      bgMask,
      cv.Rect(marginX, marginY, frameW - 2 * marginX, frameH - 2 * marginY),
      cv.Scalar.all(0),
      thickness: -1,
    );

    final (meanBg, stdBg) = cv.meanStdDev(lab, mask: bgMask);
    bgMask.dispose();

    final double tolL = math.max(22.0, stdBg.val1 * 2.4);
    final double tolA = math.max(12.0, stdBg.val2 * 2.6);
    final double tolB = math.max(12.0, stdBg.val3 * 2.6);

    final lowerBg = cv.Mat.fromScalar(
      frameH,
      frameW,
      cv.MatType.CV_8UC3,
      cv.Scalar(
        (meanBg.val1 - tolL).clamp(0, 255),
        (meanBg.val2 - tolA).clamp(0, 255),
        (meanBg.val3 - tolB).clamp(0, 255),
        0,
      ),
    );
    final upperBg = cv.Mat.fromScalar(
      frameH,
      frameW,
      cv.MatType.CV_8UC3,
      cv.Scalar(
        (meanBg.val1 + tolL).clamp(0, 255),
        (meanBg.val2 + tolA).clamp(0, 255),
        (meanBg.val3 + tolB).clamp(0, 255),
        255,
      ),
    );

    final inBgRange = cv.inRange(lab, lowerBg, upperBg);
    final fgColorMask = cv.bitwiseNOT(inBgRange);

    final blurredGray = cv.gaussianBlur(gray, (5, 5), 1.2);
    final edges = cv.canny(blurredGray, 40, 120);
    final combinedFg = cv.bitwiseOR(fgColorMask, edges);

    final closeKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9));
    final openKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5));
    final closed = cv.morphologyEx(combinedFg, cv.MORPH_CLOSE, closeKernel);
    final cleanedMask = cv.morphologyEx(closed, cv.MORPH_OPEN, openKernel);

    lab.dispose();
    gray.dispose();
    lowerBg.dispose();
    upperBg.dispose();
    inBgRange.dispose();
    fgColorMask.dispose();
    blurredGray.dispose();
    edges.dispose();
    combinedFg.dispose();
    closeKernel.dispose();
    openKernel.dispose();
    closed.dispose();

    final (contours, hierarchy) = cv.findContours(
      cleanedMask,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_SIMPLE,
    );
    hierarchy.dispose();
    cleanedMask.dispose();

    final detectedPieces = <DetectedPiece>[];
    final validContourIndices = <int>[];

    final double minPieceArea = frameArea * 0.008;
    final double maxPieceArea = frameArea * 0.55;

    for (int i = 0; i < contours.length; i++) {
      final contour = contours[i];
      final double area = cv.contourArea(contour);
      if (area < minPieceArea || area > maxPieceArea) continue;

      final rect = cv.boundingRect(contour);
      final double aspect =
          rect.width / math.max(1.0, rect.height.toDouble());
      if (aspect < 0.35 || aspect > 2.8) continue;

      final rotRect = cv.minAreaRect(contour);
      final centerNorm = Offset(
        (rotRect.center.x / frameW).clamp(0.0, 1.0),
        (rotRect.center.y / frameH).clamp(0.0, 1.0),
      );
      final bboxNorm = Rect.fromLTWH(
        (rect.x / frameW).clamp(0.0, 1.0),
        (rect.y / frameH).clamp(0.0, 1.0),
        (rect.width / frameW).clamp(0.01, 1.0),
        (rect.height / frameH).clamp(0.01, 1.0),
      );

      final double peri = cv.arcLength(contour, true);
      final approx = cv.approxPolyDP(contour, 0.012 * peri, true);
      final polyNorm = <Offset>[];
      for (int j = 0; j < approx.length; j++) {
        final pt = approx[j];
        polyNorm.add(Offset(pt.x / frameW, pt.y / frameH));
      }
      approx.dispose();

      final edgeAnalysis = _analyzeContourEdges(contour, rotRect);
      final int pieceId = detectedPieces.length + 1;

      detectedPieces.add(
        DetectedPiece(
          id: pieceId,
          boundingBoxNormalized: bboxNorm,
          centerNormalized: centerNorm,
          contourPointsNormalized: polyNorm,
          principalAngleDeg: rotRect.angle,
          edgeType: edgeAnalysis.edgeType,
          flatEdgeNormalAnglesDeg: edgeAnalysis.flatNormalsDeg,
          isLockedTarget: false,
        ),
      );
      validContourIndices.add(i);
    }

    return (
      pieces: detectedPieces,
      contours: contours,
      validIndices: validContourIndices,
    );
  }

  static cv.Mat _buildErodedMask(cv.Mat rawMask, int w, int h) {
    final int erodeRadius =
        math.max(2, (math.min(w, h) * 0.055).round());
    final erodeKernel = cv.getStructuringElement(
      cv.MORPH_ELLIPSE,
      (erodeRadius * 2 + 1, erodeRadius * 2 + 1),
    );
    final eroded = cv.erode(rawMask, erodeKernel);
    erodeKernel.dispose();

    // 若拼圖塊極小導致侵蝕後有效像素過少，退回輕微侵蝕保留內部細節
    if (cv.countNonZero(eroded) < 36) {
      eroded.dispose();
      return rawMask.clone();
    }
    return eroded;
  }

  static ({
    List<DetectedPiece> allPieces,
    SegmentedTargetPatch targetPatch,
  }) _buildCircularCoreFallback({
    required cv.Mat frameBgr,
    required int frameW,
    required int frameH,
    required Offset targetPointNormalized,
  }) {
    final double radiusPx = math.min(frameW, frameH) * 0.14;
    final int r = math.max(12, radiusPx.round());
    final int cx = (targetPointNormalized.dx * frameW).round().clamp(
          r + 2,
          math.max(r + 2, frameW - r - 2),
        );
    final int cy = (targetPointNormalized.dy * frameH).round().clamp(
          r + 2,
          math.max(r + 2, frameH - r - 2),
        );

    final roiRect = cv.Rect(
      (cx - r).clamp(0, frameW - 2),
      (cy - r).clamp(0, frameH - 2),
      (r * 2).clamp(2, frameW - (cx - r).clamp(0, frameW - 2)),
      (r * 2).clamp(2, frameH - (cy - r).clamp(0, frameH - 2)),
    );
    final croppedBgr = frameBgr.region(roiRect).clone();
    final circleMask =
        cv.Mat.zeros(roiRect.height, roiRect.width, cv.MatType.CV_8UC1);
    cv.circle(
      circleMask,
      cv.Point(roiRect.width ~/ 2, roiRect.height ~/ 2),
      (math.min(roiRect.width, roiRect.height) * 0.44).round(),
      cv.Scalar.all(255),
      thickness: -1,
    );

    final circlePoly = <Offset>[];
    for (int k = 0; k < 24; k++) {
      final double theta = k * 2 * math.pi / 24;
      circlePoly.add(
        Offset(
          ((cx + r * math.cos(theta)) / frameW).clamp(0.0, 1.0),
          ((cy + r * math.sin(theta)) / frameH).clamp(0.0, 1.0),
        ),
      );
    }

    final fallbackPiece = DetectedPiece(
      id: 1,
      boundingBoxNormalized: Rect.fromLTRB(
        ((cx - r) / frameW).clamp(0.0, 1.0),
        ((cy - r) / frameH).clamp(0.0, 1.0),
        ((cx + r) / frameW).clamp(0.0, 1.0),
        ((cy + r) / frameH).clamp(0.0, 1.0),
      ),
      centerNormalized: Offset(cx / frameW, cy / frameH),
      contourPointsNormalized: circlePoly,
      principalAngleDeg: 0.0,
      edgeType: PieceEdgeType.coreFallback,
      flatEdgeNormalAnglesDeg: const [],
      isLockedTarget: true,
    );

    return (
      allPieces: [fallbackPiece],
      targetPatch: SegmentedTargetPatch(
        pieceInfo: fallbackPiece,
        croppedBgr: croppedBgr,
        erodedMask: circleMask,
      ),
    );
  }

  /// 分析拼圖輪廓四個邊是否平直（無凹凸齒），判斷是否為「直邊外框塊」或「角落塊」
  static ({PieceEdgeType edgeType, List<double> flatNormalsDeg})
      _analyzeContourEdges(cv.VecPoint contour, cv.RotatedRect rotRect) {
    final double w = rotRect.size.width;
    final double h = rotRect.size.height;
    if (w < 20 || h < 20 || contour.length < 16) {
      return (edgeType: PieceEdgeType.interior, flatNormalsDeg: const []);
    }

    final double angleRad = rotRect.angle * math.pi / 180.0;
    final double cosA = math.cos(-angleRad);
    final double sinA = math.sin(-angleRad);
    final double cx = rotRect.center.x;
    final double cy = rotRect.center.y;

    final sideDeviations = List.generate(4, (_) => <double>[]);

    for (int i = 0; i < contour.length; i++) {
      final pt = contour[i];
      final double dx = pt.x - cx;
      final double dy = pt.y - cy;
      final double lx = dx * cosA - dy * sinA;
      final double ly = dx * sinA + dy * cosA;

      final double nx = lx / (w * 0.5);
      final double ny = ly / (h * 0.5);

      if (nx.abs() < 0.65 && ny < -0.25) {
        sideDeviations[0].add(ny.abs()); // Top
      } else if (ny.abs() < 0.65 && nx > 0.25) {
        sideDeviations[1].add(nx.abs()); // Right
      } else if (nx.abs() < 0.65 && ny > 0.25) {
        sideDeviations[2].add(ny.abs()); // Bottom
      } else if (ny.abs() < 0.65 && nx < -0.25) {
        sideDeviations[3].add(nx.abs()); // Left
      }
    }

    const localNormals = [-90.0, 0.0, 90.0, 180.0];
    final flatSideIndices = <int>[];
    final flatNormals = <double>[];

    for (int s = 0; s < 4; s++) {
      final vals = sideDeviations[s];
      if (vals.length < 4) continue;
      double minV = vals.first;
      double maxV = vals.first;
      for (final v in vals) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      if ((maxV - minV) < 0.115) {
        flatSideIndices.add(s);
        final double worldNormal = (rotRect.angle + localNormals[s]) % 360.0;
        flatNormals.add(worldNormal < 0 ? worldNormal + 360.0 : worldNormal);
      }
    }

    if (flatSideIndices.length == 2 &&
        ((flatSideIndices[1] - flatSideIndices[0]).abs() == 1 ||
            (flatSideIndices[1] - flatSideIndices[0]).abs() == 3)) {
      return (edgeType: PieceEdgeType.corner, flatNormalsDeg: flatNormals);
    } else if (flatSideIndices.length == 1) {
      return (edgeType: PieceEdgeType.border, flatNormalsDeg: flatNormals);
    }
    return (edgeType: PieceEdgeType.interior, flatNormalsDeg: const []);
  }
}
