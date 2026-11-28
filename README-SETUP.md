# Build notes

GitHub Actions now builds the debug APK automatically when Android source files change on main. See the **Actions** tab in this repository for the build result and APK artifact.

## Toolchain
- Android Studio / JDK 17
- Android SDK Platform 35
- Android NDK 27.2.12479018
- CMake 3.22.1
- ARM64 device target

Open the root folder in Android Studio only if you later want to develop locally. The cloud build uses GitHub Actions and does not require Android Studio on your computer.

The first native build fetches llama.cpp from GitHub and needs network access.

Select a separate instruct GGUF file inside the app. A small Qwen3 1.7B Q4_K_M model is a reasonable first experiment for a 6 GB device. Start with context 2048.

This is an early source scaffold, not a verified release APK. The first cloud build may expose native API or toolchain issues that need fixing. The app has no persistent chat database or token streaming yet.
