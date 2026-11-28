# Local AI Chat for Android

Android Studio starter for a local GGUF chat app using Kotlin, Jetpack Compose and llama.cpp.

## Target
- ARM64 Android devices, including Android 13
- CPU inference first; GPU acceleration intentionally disabled
- GGUF model selected separately by the user; no model bundled in APK
- Initial context: 2048 tokens

## Build
1. Install Android Studio with JDK 17, Android SDK Platform 35, Android NDK and CMake 3.22.1.
2. Open this repository root in Android Studio.
3. Allow Gradle sync. First CMake configure downloads llama.cpp from upstream, so internet is needed for the first build.
4. Run on an ARM64 Android device.

## Model
Use a small instruct GGUF initially, such as Qwen3 1.7B Q4_K_M. Download it separately to the device and choose **Select GGUF** in the app.

## Status and limitations
This is an initial source scaffold, not a verified release APK. It has not yet been compiled or tested on hardware. The llama.cpp upstream API can change; native compilation may require pinning a tested llama.cpp release and updating the JNI bridge. Chat prompt formatting is a basic ChatML-style template and model-specific chat templates may need adaptation. The app currently has no persistent chat database or token streaming.
