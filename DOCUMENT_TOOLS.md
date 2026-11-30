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


## Embedded MCP document tools

The Android app now hosts an in-process MCP server and MCP client in Kotlin.
The client performs the MCP JSON-RPC lifecycle:

1. `initialize` with protocol version `2024-11-05`.
2. `notifications/initialized`.
3. `tools/list` to discover available document tools.
4. `tools/call` to invoke the selected tool.

The server exposes four tools: `create_pdf`, `create_docx`, `create_xlsx`, and `create_csv`.
Each tool delegates file creation to the existing embedded Chaquopy Python document engine.
The app-side request detector invokes the MCP client directly, so the local model does not
need to emit tool-call JSON or understand MCP.

### Android transport and offline operation

This is an embedded in-memory transport: client and server exchange MCP JSON-RPC messages
inside the app process. It intentionally does not open a localhost port, run a Python
subprocess, or require a network connection. The protocol methods and tool schemas are
MCP-shaped, while the transport is app-internal rather than stdio or Streamable HTTP.
All document bytes are produced locally and then saved with Android Storage Access Framework.

### Security

Only the four fixed document tools are exposed. No arbitrary Python, shell command, or
model-provided filesystem path is executed. The server selects the output format from the
tool name and validates that the Python engine returned a non-empty file before the save UI
receives it.
