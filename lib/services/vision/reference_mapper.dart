import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import '../../models/puzzle_project.dart';
import '../ai/model_asset_manager.dart';
import '../ai/ort_vision_engine.dart';

/// 「1張全貌底圖 + 多張高解析局部圖」混合映射與光影正規化服務
///
/// 1. 提供智慧抗色偏前處理 (LAB 空間 + CLAHE 局部對比度均衡 + 色度均值校正)。
/// 2. 採用 **XFeat 輕量神經網路特徵 + USAC_MAGSAC 單應性估計**（支援 0°/90°/180°/270° 自動方向對齊），
///    將每張「高解析度局部特寫圖 (DetailTile)」精確映射回「全貌底圖 (Overview)」，徹底克服外盒反光與斜拍變形。
class ReferenceMapper {
  /// 智慧抗色偏與局部對比增強
  static ({cv.Mat normalizedBgr, cv.Mat claheGray, cv.Mat labImage})
      normalizeIlluminationAndColor(cv.Mat bgrInput) {
    final lab = cv.cvtColor(bgrInput, cv.COLOR_BGR2Lab);
    final channels = cv.split(lab);
    final lChannel = channels[0];
    final aChannel = channels[1];
    final bChannel = channels[2];

    final clahe = cv.createCLAHE(clipLimit: 2.5, tileGridSize: (8, 8));
    final lClahe = clahe.apply(lChannel);
    clahe.dispose();

    final double meanA = cv.mean(aChannel).val1;
    final double meanB = cv.mean(bChannel).val1;
    final double deltaA = (128.0 - meanA).clamp(-18.0, 18.0);
    final double deltaB = (128.0 - meanB).clamp(-22.0, 22.0);

    final aCorrected = cv.convertScaleAbs(aChannel, alpha: 1.0, beta: deltaA);
    final bCorrected = cv.convertScaleAbs(bChannel, alpha: 1.0, beta: deltaB);

    final mergedVec = cv.VecMat.fromList([lClahe, aCorrected, bCorrected]);
    final normalizedLab = cv.merge(mergedVec);
    final normalizedBgr = cv.cvtColor(normalizedLab, cv.COLOR_Lab2BGR);

    lab.dispose();
    channels.dispose();
    lChannel.dispose();
    aChannel.dispose();
    bChannel.dispose();
    aCorrected.dispose();
    bCorrected.dispose();
    mergedVec.dispose();

    return (
      normalizedBgr: normalizedBgr,
      claheGray: lClahe,
      labImage: normalizedLab,
    );
  }

  /// 計算 Sobel 邊緣梯度幅值圖 (0~255 uint8)
  static cv.Mat computeGradientMagnitude(cv.Mat gray) {
    final gradX = cv.sobel(gray, cv.MatType.CV_16S, 1, 0, ksize: 3);
    final gradY = cv.sobel(gray, cv.MatType.CV_16S, 0, 1, ksize: 3);
    final absX = cv.convertScaleAbs(gradX);
    final absY = cv.convertScaleAbs(gradY);
    final grad = cv.addWeighted(absX, 0.5, absY, 0.5, 0);

    gradX.dispose();
    gradY.dispose();
    absX.dispose();
    absY.dispose();
    return grad;
  }

  /// 在獨立背景 Isolate 中執行高畫質局部圖 XFeat + MAGSAC++ 對齊，完全不阻塞 UI 動畫
  static Future<DetailTile> alignDetailTileAsync({
    required String tileId,
    required String label,
    required String tileImagePath,
    required String overviewImagePath,
  }) async {
    final modelPaths = await ModelAssetManager.ensureModelsReady();
    final jsonMap = await Isolate.run<Map<String, dynamic>>(() {
      final engine = OrtVisionEngine();
      try {
        engine.initialize(modelPaths, intraThreads: 4);
        final tile = alignDetailTileToOverview(
          tileId: tileId,
          label: label,
          tileImagePath: tileImagePath,
          overviewImagePath: overviewImagePath,
          aiEngine: engine,
        );
        return tile.toJson();
      } finally {
        engine.disposeSync();
      }
    });
    return DetailTile.fromJson(jsonMap);
  }

  /// 將新拍攝的「高畫質局部特寫圖」透過 XFeat 神經特徵與 USAC_MAGSAC 對齊至全貌底圖
  static DetailTile alignDetailTileToOverview({
    required String tileId,
    required String label,
    required String tileImagePath,
    required String overviewImagePath,
    OrtVisionEngine? aiEngine,
  }) {
    final overviewMat = cv.imread(overviewImagePath);
    final tileMat = cv.imread(tileImagePath);

    if (overviewMat.isEmpty || tileMat.isEmpty) {
      overviewMat.dispose();
      tileMat.dispose();
      throw Exception('無法讀取全貌圖或局部特寫圖');
    }

    final int ovW = overviewMat.cols;
    final int ovH = overviewMat.rows;
    final int tileW = tileMat.cols;
    final int tileH = tileMat.rows;

    final ovNorm = normalizeIlluminationAndColor(overviewMat);
    final tileNorm = normalizeIlluminationAndColor(tileMat);

    try {
      List<double>? bestH;
      int bestInliers = 0;

      // 優先使用 XFeat 神經網路特徵 + 支援手機橫/直拍 4 向自動對齊
      if (aiEngine != null && aiEngine.isInitialized) {
        final ovFeats = aiEngine.extractXFeatSingle(
          ovNorm.claheGray,
          maxDim: 1152,
          topK: 2560,
        );

        if (ovFeats.count >= 16) {
          const rotCodes = <int?>[
            null,
            cv.ROTATE_90_CLOCKWISE,
            cv.ROTATE_180,
            cv.ROTATE_90_COUNTERCLOCKWISE,
          ];

          for (int rIdx = 0; rIdx < rotCodes.length; rIdx++) {
            final code = rotCodes[rIdx];
            final cv.Mat candidateGray = code == null
                ? tileNorm.claheGray
                : cv.rotate(tileNorm.claheGray, code);

            try {
              final tileFeats = aiEngine.extractXFeatSingle(
                candidateGray,
                maxDim: 1152,
                topK: 2048,
              );

              if (tileFeats.count >= 12) {
                final matched = matchXFeatMutualNN(
                  query: tileFeats,
                  target: ovFeats,
                  minCosineSim: 0.73,
                );

                if (matched.srcPts.length >= 8) {
                  final fit = estimateHomographyMagsac(
                    srcPts: matched.srcPts,
                    dstPts: matched.dstPts,
                    reprojThreshold: 5.0,
                  );

                  if (fit != null && fit.inliers > bestInliers) {
                    // 將旋轉後的座標系合成回原始 tileMat 像素座標系：p_rot = R * p_orig => H_total = H_rot * R
                    final rotM = _origToRotatedHomography(
                      origW: tileW.toDouble(),
                      origH: tileH.toDouble(),
                      rotIndex: rIdx,
                    );
                    bestH = _multiplyMat3x3(fit.h, rotM);
                    bestInliers = fit.inliers;

                    // 若正向已取得高數量內點則無需額外測試其他旋轉方向
                    if (rIdx == 0 && bestInliers >= 32) {
                      break;
                    }
                  }
                }
              }
            } finally {
              if (!identical(candidateGray, tileNorm.claheGray)) {
                candidateGray.dispose();
              }
            }
          }
        }
      }

      // 保底機制：若未傳入 AI 引擎，回退使用 AKAZE
      if (bestH == null || bestInliers < 6) {
        final fallback = _alignWithAkazeFallback(
          ovGray: ovNorm.claheGray,
          tileGray: tileNorm.claheGray,
        );
        if (fallback != null && fallback.inliers > bestInliers) {
          bestH = fallback.h;
          bestInliers = fallback.inliers;
        }
      }

      Rect? coverageNormalized;
      if (bestH != null && bestInliers >= 6) {
        final tempTile = DetailTile(
          id: tileId,
          label: label,
          imagePath: tileImagePath,
          width: tileW,
          height: tileH,
          homographyToOverview: bestH,
        );

        final corners = [
          tempTile.projectToOverviewPixel(0, 0),
          tempTile.projectToOverviewPixel(tileW.toDouble(), 0),
          tempTile.projectToOverviewPixel(tileW.toDouble(), tileH.toDouble()),
          tempTile.projectToOverviewPixel(0, tileH.toDouble()),
        ].whereType<Offset>().toList();

        if (corners.length == 4) {
          double minX = corners.first.dx;
          double maxX = corners.first.dx;
          double minY = corners.first.dy;
          double maxY = corners.first.dy;
          for (final c in corners) {
            minX = math.min(minX, c.dx);
            maxX = math.max(maxX, c.dx);
            minY = math.min(minY, c.dy);
            maxY = math.max(maxY, c.dy);
          }
          coverageNormalized = Rect.fromLTRB(
            (minX / ovW).clamp(0.0, 1.0),
            (minY / ovH).clamp(0.0, 1.0),
            (maxX / ovW).clamp(0.0, 1.0),
            (maxY / ovH).clamp(0.0, 1.0),
          );
        } else {
          bestH = null;
          bestInliers = 0;
        }
      } else {
        bestH = null;
        bestInliers = 0;
      }

      return DetailTile(
        id: tileId,
        label: label,
        imagePath: tileImagePath,
        width: tileW,
        height: tileH,
        homographyToOverview: bestH,
        coverageRectNormalized: coverageNormalized,
        inlierCount: bestInliers,
      );
    } finally {
      ovNorm.normalizedBgr.dispose();
      ovNorm.claheGray.dispose();
      ovNorm.labImage.dispose();
      tileNorm.normalizedBgr.dispose();
      tileNorm.claheGray.dispose();
      tileNorm.labImage.dispose();
      overviewMat.dispose();
      tileMat.dispose();
    }
  }

  /// 高速雙向最近鄰 (Mutual Nearest Neighbor) + 餘弦鑑別度過濾器（供 ReferenceMapper 與 PuzzleMatcher 共用）
  static ({List<cv.Point2f> srcPts, List<cv.Point2f> dstPts})
      matchXFeatMutualNN({
    required XFeatKeypoints query,
    required XFeatKeypoints target,
    double minCosineSim = 0.74,
    double minMargin = 0.02,
  }) {
    final int nQ = query.count;
    final int nT = target.count;
    if (nQ < 4 || nT < 4) {
      return (srcPts: const [], dstPts: const []);
    }

    final Float32List qDesc = query.descriptors;
    final Float32List tDesc = target.descriptors;

    final bestTForQ = Int32List(nQ);
    final bestSimForQ = Float32List(nQ);
    final secondSimForQ = Float32List(nQ);

    final bestQForT = Int32List(nT);
    final bestSimForT = Float32List(nT);
    for (int j = 0; j < nT; j++) {
      bestQForT[j] = -1;
      bestSimForT[j] = -2.0;
    }

    for (int i = 0; i < nQ; i++) {
      final int qOff = i * 64;
      int topJ = -1;
      double top1 = -2.0;
      double top2 = -2.0;

      for (int j = 0; j < nT; j++) {
        final int tOff = j * 64;
        double dot = 0.0;
        for (int d = 0; d < 64; d += 4) {
          dot += qDesc[qOff + d] * tDesc[tOff + d] +
              qDesc[qOff + d + 1] * tDesc[tOff + d + 1] +
              qDesc[qOff + d + 2] * tDesc[tOff + d + 2] +
              qDesc[qOff + d + 3] * tDesc[tOff + d + 3];
        }

        if (dot > top1) {
          top2 = top1;
          top1 = dot;
          topJ = j;
        } else if (dot > top2) {
          top2 = dot;
        }

        if (dot > bestSimForT[j]) {
          bestSimForT[j] = dot;
          bestQForT[j] = i;
        }
      }

      bestTForQ[i] = topJ;
      bestSimForQ[i] = top1;
      secondSimForQ[i] = top2;
    }

    final srcPts = <cv.Point2f>[];
    final dstPts = <cv.Point2f>[];

    for (int i = 0; i < nQ; i++) {
      final int j = bestTForQ[i];
      if (j < 0) continue;
      final double sim1 = bestSimForQ[i];
      if (sim1 < minCosineSim) continue;
      if (bestQForT[j] != i) continue;
      if ((sim1 - secondSimForQ[i]) < minMargin) continue;

      srcPts.add(cv.Point2f(query.xy[i * 2], query.xy[i * 2 + 1]));
      dstPts.add(cv.Point2f(target.xy[j * 2], target.xy[j * 2 + 1]));
    }

    return (srcPts: srcPts, dstPts: dstPts);
  }

  /// 使用 OpenCV 4 USAC_MAGSAC 進行無閾值敏感度的高精度單應性矩陣擬合
  static ({List<double> h, int inliers})? estimateHomographyMagsac({
    required List<cv.Point2f> srcPts,
    required List<cv.Point2f> dstPts,
    double reprojThreshold = 4.5,
  }) {
    if (srcPts.length < 4 || srcPts.length != dstPts.length) return null;

    final srcVec = cv.VecPoint2f.fromList(srcPts);
    final dstVec = cv.VecPoint2f.fromList(dstPts);
    final srcMat = cv.Mat.fromVec(srcVec);
    final dstMat = cv.Mat.fromVec(dstVec);
    final inlierMask = cv.Mat.empty();
    cv.Mat? hMat;

    try {
      hMat = cv.findHomography(
        srcMat,
        dstMat,
        method: cv.USAC_MAGSAC,
        ransacReprojThreshold: reprojThreshold,
        mask: inlierMask,
        maxIters: 2500,
        confidence: 0.995,
      );

      if (hMat.isEmpty || hMat.rows != 3 || hMat.cols != 3) {
        return null;
      }

      final int inliers = cv.countNonZero(inlierMask);
      final h = <double>[
        hMat.at<double>(0, 0),
        hMat.at<double>(0, 1),
        hMat.at<double>(0, 2),
        hMat.at<double>(1, 0),
        hMat.at<double>(1, 1),
        hMat.at<double>(1, 2),
        hMat.at<double>(2, 0),
        hMat.at<double>(2, 1),
        hMat.at<double>(2, 2),
      ];
      if (h.any((v) => !v.isFinite)) return null;
      return (h: h, inliers: inliers);
    } finally {
      srcVec.dispose();
      dstVec.dispose();
      srcMat.dispose();
      dstMat.dispose();
      inlierMask.dispose();
      hMat?.dispose();
    }
  }

  static ({List<double> h, int inliers})? _alignWithAkazeFallback({
    required cv.Mat ovGray,
    required cv.Mat tileGray,
  }) {
    final akaze = cv.AKAZE.empty();
    final matcher = cv.BFMatcher.create(type: cv.NORM_HAMMING);
    try {
      final (kpOv, descOv) = akaze.detectAndCompute(ovGray, cv.Mat.empty());
      final (kpTile, descTile) =
          akaze.detectAndCompute(tileGray, cv.Mat.empty());
      try {
        if (descOv.isEmpty ||
            descTile.isEmpty ||
            kpOv.length < 8 ||
            kpTile.length < 8) {
          return null;
        }
        final knn = matcher.knnMatch(descTile, descOv, 2);
        final srcPts = <cv.Point2f>[];
        final dstPts = <cv.Point2f>[];
        for (int i = 0; i < knn.length; i++) {
          final pair = knn[i];
          if (pair.length >= 2 && pair[0].distance < 0.78 * pair[1].distance) {
            final pT = kpTile[pair[0].queryIdx];
            final pO = kpOv[pair[0].trainIdx];
            srcPts.add(cv.Point2f(pT.x, pT.y));
            dstPts.add(cv.Point2f(pO.x, pO.y));
          }
        }
        knn.dispose();
        if (srcPts.length < 8) return null;
        return estimateHomographyMagsac(
          srcPts: srcPts,
          dstPts: dstPts,
          reprojThreshold: 5.0,
        );
      } finally {
        kpOv.dispose();
        descOv.dispose();
        kpTile.dispose();
        descTile.dispose();
      }
    } finally {
      akaze.dispose();
      matcher.dispose();
    }
  }

  static List<double> _origToRotatedHomography({
    required double origW,
    required double origH,
    required int rotIndex,
  }) {
    switch (rotIndex) {
      case 1: // ROTATE_90_CLOCKWISE: (x', y') = (origH - 1 - y, x)
        return [0.0, -1.0, origH - 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
      case 2: // ROTATE_180: (x', y') = (origW - 1 - x, origH - 1 - y)
        return [-1.0, 0.0, origW - 1.0, 0.0, -1.0, origH - 1.0, 0.0, 0.0, 1.0];
      case 3: // ROTATE_90_COUNTERCLOCKWISE: (x', y') = (y, origW - 1 - x)
        return [0.0, 1.0, 0.0, -1.0, 0.0, origW - 1.0, 0.0, 0.0, 1.0];
      default:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
  }

  static List<double> _multiplyMat3x3(List<double> a, List<double> b) {
    final out = List<double>.filled(9, 0.0);
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
            a[r * 3 + 1] * b[1 * 3 + c] +
            a[r * 3 + 2] * b[2 * 3 + c];
      }
    }
    return out;
  }
}
