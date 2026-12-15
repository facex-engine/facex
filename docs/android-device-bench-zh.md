# 在 Android ARM64 真机上测量 FaceX

适用于 Android 7.0（API 24）及以上的 arm64-v8a 设备。在电脑上解压测试包，安装 ADB，在设备上开启 USB 调试并授权。准备本地的 XS 识别权重和 YuNet 检测权重。测试包内的 160×160 RGB 样本用于构造两个可重复的场景。

在解压目录执行以下命令。将两个权重文件放在当前目录，或将前两个文件名替换为它们的实际路径。

```sh
adb shell mkdir -p /data/local/tmp/facex-bench
adb push edgeface_xs_fp32.bin /data/local/tmp/facex-bench/xs.bin
adb push yunet_fp32.bin /data/local/tmp/facex-bench/yunet.bin
adb push libfacex.so facex-device-bench test_face_160.raw /data/local/tmp/facex-bench/
adb shell 'cd /data/local/tmp/facex-bench && chmod 755 facex-device-bench && LD_LIBRARY_PATH=$PWD ./facex-device-bench xs.bin yunet.bin test_face_160.raw 48'
```

每个场景预热 5 次，然后报告 48 次检测、对齐和识别的中位数与 p95，以及整个进程的峰值 RSS（KiB）。第二个场景在 640×480 画面中平铺同一张脸的五份副本。设备型号、SoC、平台和 Android API 级别会随结果输出，部分旧系统可能返回 unknown。结果不包含相机采集、YUV 转 RGB、显示或能耗。在相同设备温度、电源模式和样本数下比较两个版本，并保留各测试包的 REVISION。

从源码构建时先运行 `bash tools/build_android_arm64.sh out`，再运行 `bash tools/build_android_device_bench.sh out`。将 `tests/test_face_160.raw` 与这两个二进制文件复制到同一目录。权重的准备方法见[Android 接入说明](https://github.com/facex-engine/facex/blob/7c5b8dbdd7815334572f26a254d8a17c8f73e3a3/docs/android-arm64-zh.md)与[原生构建说明](https://github.com/facex-engine/facex/blob/293526a74c78d47bb795deddb410a4ea41ffc07d/README.md#build-the-native-runtime)。
