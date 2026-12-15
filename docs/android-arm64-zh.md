# Android ARM64 离线接入

适用于使用 NDK 的摄像头、终端和手机应用。目标为 arm64-v8a、Android API 24 及以上。此构建使用单线程 FP32 CPU 推理，每个推理句柄可以重复使用。设备端不需要网络连接。

在 Linux 或 macOS 开发机安装 Android NDK 后，从仓库根目录运行以下命令。持续集成使用 NDK 27.2.12479018。

```sh
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/27.2.12479018"
bash tools/build_android_arm64.sh build/android/arm64-v8a
```

将输出的 `libfacex.so` 放在应用模块的 `src/main/jniLibs/arm64-v8a/`，在 JNI 的 C 或 C++ 代码中包含同目录输出的 `facex.h` 并链接此库。也可以将 `libfacex.a` 静态链接进自己的 JNI 库。Java 或 Kotlin 应用需自行提供 JNI 接口。

识别需要本地的 `edgeface_xs_fp32.bin`。将权重放在应用可直接读取的文件路径，然后调用 `facex_init(path, NULL, NULL)`。识别已对齐的人脸时，将 112 × 112 的 RGB 图像按 HWC 排列并归一化到 [−1, 1]，调用 `facex_embed` 获取 512 个浮点数。检测原始图像还需要本地 YuNet 权重，并在初始化时传入其路径。推理结束后调用 `facex_free`。模型文件单独分发。

持续集成验证共享库的依赖、公开符号和 16 KiB ELF 段对齐，并用官方 XS 权重比较八个输入在 Android ARM64 静态测试程序与 Linux FP32 参考程序上的输出。Android ARM64 测试程序通过 QEMU 用户模式运行。真机延迟、功耗、APK 打包和厂商 NPU 需要在目标设备上单独验证。

在真机上测量单人和五人场景的 p95 与峰值内存，请参考[离线设备测试说明](android-device-bench-zh.md)。
