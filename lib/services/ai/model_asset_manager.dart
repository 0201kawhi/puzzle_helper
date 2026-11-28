import 'dart:io';
import 'package:flutter/services.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

/// 可跨 Dart Isolate 安全傳遞的本地 ONNX 模型檔案路徑組
class AiModelPaths {
  final String xfeatExtractorPath;
  final String dinov3DensePath;
  final String edgeSamRoiSegPath;

  const AiModelPaths({
    required this.xfeatExtractorPath,
    required this.dinov3DensePath,
    required this.edgeSamRoiSegPath,
  });

  Map<String, String> toJson() => {
        'xfeatExtractorPath': xfeatExtractorPath,
        'dinov3DensePath': dinov3DensePath,
        'edgeSamRoiSegPath': edgeSamRoiSegPath,
      };

  factory AiModelPaths.fromJson(Map<String, dynamic> json) {
    return AiModelPaths(
      xfeatExtractorPath: json['xfeatExtractorPath'] as String,
      dinov3DensePath: json['dinov3DensePath'] as String,
      edgeSamRoiSegPath: json['edgeSamRoiSegPath'] as String,
    );
  }
}

/// 負責在主 Isolate 將打包於 Flutter Assets 的量化 ONNX 模型解開至本地快取目錄，
/// 供背景視覺 Isolate 以原生 C++ 檔案串流零拷貝載入 ONNX Runtime Session。
class ModelAssetManager {
  static const String _modelCacheFolder = 'ai_models_v2_2026';
  static const String _versionStampFile = 'models_version.txt';
  static const String _currentModelVersion = 'v2.0.0-xfeat-dinov3-edgesam';

  static const String _xfeatFileName = 'xfeat_extractor.onnx';
  static const String _dinov3FileName = 'dinov3_dense.onnx';
  static const String _edgeSamFileName = 'edgesam_roi_seg.onnx';

  static AiModelPaths? _cachedPaths;
  static Future<AiModelPaths>? _inflightInit;

  /// 確保三個核心 ONNX 模型皆已寫入應用支援目錄，回傳可供 Isolate 直接讀取的路徑
  static Future<AiModelPaths> ensureModelsReady() {
    if (_cachedPaths != null) {
      return Future.value(_cachedPaths!);
    }
    _inflightInit ??= _extractIfNeeded();
    return _inflightInit!;
  }

  static Future<AiModelPaths> _extractIfNeeded() async {
    try {
      final supportDir = await getApplicationSupportDirectory();
      final modelDir = Directory(p.join(supportDir.path, _modelCacheFolder));
      if (!await modelDir.exists()) {
        await modelDir.create(recursive: true);
      }

      final stampFile = File(p.join(modelDir.path, _versionStampFile));
      String existingStamp = '';
      if (await stampFile.exists()) {
        existingStamp = (await stampFile.readAsString()).trim();
      }
      final bool forceOverwrite = existingStamp != _currentModelVersion;

      final xfeatPath = await _copyAssetToFile(
        assetKey: 'assets/models/$_xfeatFileName',
        targetFile: File(p.join(modelDir.path, _xfeatFileName)),
        forceOverwrite: forceOverwrite,
      );
      final dinov3Path = await _copyAssetToFile(
        assetKey: 'assets/models/$_dinov3FileName',
        targetFile: File(p.join(modelDir.path, _dinov3FileName)),
        forceOverwrite: forceOverwrite,
      );
      final edgeSamPath = await _copyAssetToFile(
        assetKey: 'assets/models/$_edgeSamFileName',
        targetFile: File(p.join(modelDir.path, _edgeSamFileName)),
        forceOverwrite: forceOverwrite,
      );

      if (forceOverwrite) {
        await stampFile.writeAsString(_currentModelVersion, flush: true);
      }

      final paths = AiModelPaths(
        xfeatExtractorPath: xfeatPath,
        dinov3DensePath: dinov3Path,
        edgeSamRoiSegPath: edgeSamPath,
      );
      _cachedPaths = paths;
      return paths;
    } finally {
      _inflightInit = null;
    }
  }

  static Future<String> _copyAssetToFile({
    required String assetKey,
    required File targetFile,
    required bool forceOverwrite,
  }) async {
    if (!forceOverwrite &&
        await targetFile.exists() &&
        await targetFile.length() > 4096) {
      return targetFile.path;
    }

    final byteData = await rootBundle.load(assetKey);
    final bytes = byteData.buffer.asUint8List(
      byteData.offsetInBytes,
      byteData.lengthInBytes,
    );

    final tempFile = File('${targetFile.path}.tmp');
    await tempFile.writeAsBytes(bytes, flush: true);
    if (await targetFile.exists()) {
      await targetFile.delete();
    }
    await tempFile.rename(targetFile.path);
    return targetFile.path;
  }
}
