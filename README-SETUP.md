# Build notes

- Android Studio + JDK 17
- Android SDK Platform 35
- Android NDK and CMake 3.22.1
- ARM64 device / emulator target

Open the root folder in Android Studio and let Gradle sync. The initial CMake configuration fetches llama.cpp from GitHub and requires network access.

Select a separate instruct GGUF file inside the app. A small Qwen3 1.7B Q4_K_M model is a reasonable first test for a 6 GB device. Begin with context 2048 and close other memory-heavy apps.

Not compiled or device-tested yet. Treat as a development starter, not a production APK.
