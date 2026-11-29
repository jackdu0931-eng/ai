# Offline document generation

Local AI can create documents offline through its embedded Chaquopy Python runtime.

## Supported outputs

- **PDF:** Python builds Markdown content; the app's existing offline Chromium-based PDF renderer produces the PDF.
- **DOCX:** Python writes a minimal Office Open XML Word package using only the Python standard library.
- **XLSX:** Python writes a minimal Office Open XML workbook using inline strings and numeric cells.
- **CSV:** Python writes UTF-8-with-BOM CSV files.

## Runtime architecture

1. The local llama.cpp model is instructed to return a `create_document` JSON tool request for explicit document-generation prompts.
2. Kotlin validates the request using `DocumentToolRouter`.
3. `PythonDocumentEngine` invokes `document_engine.py` through Chaquopy.
4. Python writes the generated file into Chaquopy's app-private `HOME/generated_docs` directory.
5. Kotlin opens the Android Storage Access Framework save dialog and copies the file to the selected destination.

No arbitrary model-generated Python is executed. The Python engine uses only the standard library, avoiding third-party Android wheel dependencies.

## Build requirements

- JDK 17
- Gradle 8.9
- Android SDK / Build Tools
- Android NDK and CMake 3.22.1
- Python 3.11 on the build machine (Chaquopy build interpreter)
- Android ABI: `arm64-v8a`

Build the debug APK:

```bash
gradle --no-daemon :app:assembleDebug
```

The generated APK is located at `app/build/outputs/apk/debug/app-debug.apk`.

## Device validation

After installing the APK, load a GGUF model and test:

- `Create a PDF about urban geography.`
- `Create a Word assignment about agricultural technology.`
- `Create an Excel workbook with a city population table.`
- `Create a CSV with three columns and five rows.`

The first Gradle build downloads Chaquopy and Android build dependencies. Document generation itself works offline after installation.
