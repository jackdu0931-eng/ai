#include <jni.h>
#include <android/log.h>
#include <string>
#include <vector>
#include <mutex>
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include "llama.h"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "LocalAI", __VA_ARGS__)
static std::mutex g_mutex;
static llama_model* g_model = nullptr;
static llama_context* g_context = nullptr;
static llama_sampler* g_sampler = nullptr;
static const llama_vocab* g_vocab = nullptr;
static int g_prompt_tokens = 0;
static int g_completion_tokens = 0;
static int g_context_capacity = 0;
static std::atomic<bool> g_cancel_requested{false};
static int g_prompt_batch_size = 128;
static int g_cpu_threads = 4;
static int g_micro_batch_size = 128;

static bool localai_abort_callback(void*) {
    return g_cancel_requested.load(std::memory_order_relaxed);
}

static void release_locked() {
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_context) { llama_free(g_context); g_context = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    g_vocab = nullptr;
    g_prompt_tokens = 0;
    g_completion_tokens = 0;
    g_context_capacity = 0;
    g_cancel_requested.store(false, std::memory_order_relaxed);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_localai_chat_NativeLlama_loadModelNative(JNIEnv* env, jobject, jstring path_string, jint ctx_size, jint threads, jint batch_size, jint micro_batch_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_locked();
    const char* path = env->GetStringUTFChars(path_string, nullptr);
    if (!path) return JNI_FALSE;
    llama_model_params mp = llama_model_default_params();
    // Experimental Vulkan build: offload a conservative 20 layers to the GPU.
    // Set to 0 here to force CPU-only inference if the device driver is unstable.
    mp.n_gpu_layers = 20;
    g_model = llama_model_load_from_file(path, mp);
    env->ReleaseStringUTFChars(path_string, path);
    if (!g_model) { LOGE("Model load failed"); return JNI_FALSE; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)std::max(512, std::min(32768, (int)ctx_size));
    g_prompt_batch_size = std::min(std::clamp((int)batch_size, 16, 2048), (int)cp.n_ctx);
    g_micro_batch_size = std::min(std::clamp((int)micro_batch_size, 16, 2048), g_prompt_batch_size);
    const unsigned int detected_threads = std::max(1u, std::thread::hardware_concurrency());
    g_cpu_threads = std::clamp((int)threads, 1, (int)detected_threads);
    cp.n_batch = std::min<uint32_t>(cp.n_ctx, (uint32_t)g_prompt_batch_size);
    cp.n_ubatch = std::min<uint32_t>(cp.n_batch, (uint32_t)g_micro_batch_size);
    cp.n_threads = g_cpu_threads;
    cp.n_threads_batch = g_cpu_threads;
    g_context = llama_init_from_model(g_model, cp);
    if (!g_context) { release_locked(); return JNI_FALSE; }
    g_vocab = llama_model_get_vocab(g_model);
    g_context_capacity = (int)cp.n_ctx;
    g_cancel_requested.store(false, std::memory_order_relaxed);
    llama_set_abort_callback(g_context, localai_abort_callback, nullptr);
    g_sampler = llama_sampler_init_greedy();
    return g_sampler ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_localai_chat_NativeLlama_generateNative(JNIEnv* env, jobject, jobjectArray role_array, jobjectArray content_array, jint max_tokens, jfloat temperature, jint top_k, jfloat top_p, jfloat min_p, jfloat repeat_penalty, jobject listener) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model || !g_context || !g_vocab || !g_sampler) return env->NewStringUTF("No model loaded.");
    const jsize role_count = env->GetArrayLength(role_array);
    const jsize content_count = env->GetArrayLength(content_array);
    if (role_count == 0 || role_count != content_count) return env->NewStringUTF("Invalid chat messages.");
    std::vector<std::string> roles, contents;
    roles.reserve(role_count); contents.reserve(content_count);
    for (jsize i = 0; i < role_count; ++i) {
        auto role = (jstring) env->GetObjectArrayElement(role_array, i);
        auto content = (jstring) env->GetObjectArrayElement(content_array, i);
        if (!role || !content) return env->NewStringUTF("Invalid chat message.");
        const char* role_chars = env->GetStringUTFChars(role, nullptr);
        const char* content_chars = env->GetStringUTFChars(content, nullptr);
        if (!role_chars || !content_chars) return env->NewStringUTF("Could not read chat message.");
        roles.emplace_back(role_chars); contents.emplace_back(content_chars);
        env->ReleaseStringUTFChars(role, role_chars); env->ReleaseStringUTFChars(content, content_chars);
        env->DeleteLocalRef(role); env->DeleteLocalRef(content);
    }
    std::vector<llama_chat_message> messages;
    messages.reserve(role_count);
    for (jsize i = 0; i < role_count; ++i) messages.push_back({roles[i].c_str(), contents[i].c_str()});
    const char* chat_template = llama_model_chat_template(g_model, nullptr);
    if (!chat_template) return env->NewStringUTF("This GGUF has no embedded chat template. Choose an instruction-tuned GGUF with a chat template.");
    int32_t prompt_size = llama_chat_apply_template(chat_template, messages.data(), messages.size(), true, nullptr, 0);
    if (prompt_size <= 0 || prompt_size > 131072) return env->NewStringUTF("The model chat template could not format this conversation.");
    std::vector<char> prompt_buffer((size_t)prompt_size + 1);
    int32_t formatted = llama_chat_apply_template(chat_template, messages.data(), messages.size(), true, prompt_buffer.data(), (int32_t)prompt_buffer.size());
    if (formatted < 0 || formatted > prompt_size) return env->NewStringUTF("Chat template formatting failed.");
    std::string prompt(prompt_buffer.data(), (size_t)formatted);
    int n = -llama_tokenize(g_vocab, prompt.c_str(), (int32_t)prompt.size(), nullptr, 0, false, true);
    if (n <= 0 || n > 32768) return env->NewStringUTF("Prompt too long.");
    std::vector<llama_token> tokens(n);
    int count = llama_tokenize(g_vocab, prompt.c_str(), (int32_t)prompt.size(), tokens.data(), n, false, true);
    if (count < 0) return env->NewStringUTF("Tokenization failed.");
    tokens.resize(count);
    g_prompt_tokens = (int)tokens.size();
    g_completion_tokens = 0;
    if (g_prompt_tokens >= g_context_capacity) return env->NewStringUTF("Prompt is larger than the context window; increase context or shorten the chat.");
    llama_memory_clear(llama_get_memory(g_context), true);
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    auto sampler_params = llama_sampler_chain_default_params();
    g_sampler = llama_sampler_chain_init(sampler_params);
    if (!g_sampler) return env->NewStringUTF("Sampler initialization failed.");
    llama_sampler_chain_add(g_sampler, llama_sampler_init_penalties(llama_vocab_n_tokens(g_vocab), 64, std::max(1.0f, (float)repeat_penalty), 0.0f, 0.0f));
    if (top_k > 0) llama_sampler_chain_add(g_sampler, llama_sampler_init_top_k(std::clamp((int)top_k, 1, 200)));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_top_p(std::clamp((float)top_p, 0.05f, 1.0f), 1));
    if (min_p > 0.0f) llama_sampler_chain_add(g_sampler, llama_sampler_init_min_p(std::clamp((float)min_p, 0.0f, 1.0f), 1));
    if (temperature <= 0.01f) llama_sampler_chain_add(g_sampler, llama_sampler_init_greedy());
    else { llama_sampler_chain_add(g_sampler, llama_sampler_init_temp(std::clamp((float)temperature, 0.05f, 2.0f))); llama_sampler_chain_add(g_sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED)); }
    jclass listener_class = env->GetObjectClass(listener);
    jmethodID on_token = listener_class ? env->GetMethodID(listener_class, "onToken", "(Ljava/lang/String;)V") : nullptr;
    jmethodID on_progress = listener_class ? env->GetMethodID(listener_class, "onProgress", "(Ljava/lang/String;)V") : nullptr;

    // Measure prompt processing separately from token generation.
    const auto prefill_started = std::chrono::steady_clock::now();
    // Larger prompt batches reduce dispatch overhead; llama.cpp internally splits
    // them into the configured micro-batches to bound working memory.
    const int prompt_chunk_size = g_prompt_batch_size;
    for (int offset = 0; offset < (int)tokens.size(); offset += prompt_chunk_size) {
        if (g_cancel_requested.load(std::memory_order_relaxed)) {
            return env->NewStringUTF("Generation stopped while evaluating the prompt.");
        }
        const int chunk_count = std::min(prompt_chunk_size, (int)tokens.size() - offset);
        llama_batch prompt_batch = llama_batch_get_one(tokens.data() + offset, chunk_count);
        if (llama_decode(g_context, prompt_batch) != 0) {
            if (g_cancel_requested.load(std::memory_order_relaxed)) return env->NewStringUTF("Generation stopped while evaluating the prompt.");
            return env->NewStringUTF("Prompt evaluation failed; try shorter input or a smaller context.");
        }
        if (on_progress) {
            const int done = std::min(offset + chunk_count, (int)tokens.size());
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_started).count();
            const int rate = elapsed > 0.0 ? (int)(done / elapsed) : 0;
            std::string progress = "Prompt prefill: " + std::to_string(done) + "/" +
                std::to_string(tokens.size()) + " tokens • " + std::to_string(rate) + " tok/s";
            jstring message = env->NewStringUTF(progress.c_str());
            env->CallVoidMethod(listener, on_progress, message);
            env->DeleteLocalRef(message);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
    }
    const auto generation_started = std::chrono::steady_clock::now();
    std::string result;
    const int available_tokens = std::max(0, g_context_capacity - g_prompt_tokens);
    const int requested_tokens = (int)max_tokens <= 0 ? available_tokens : (int)max_tokens;
    const int limit = std::min(requested_tokens, available_tokens);
    for (int i = 0; i < limit; ++i) {
        llama_token tok = llama_sampler_sample(g_sampler, g_context, -1);
        if (llama_vocab_is_eog(g_vocab, tok)) break;
        char piece[512];
        int bytes = llama_token_to_piece(g_vocab, tok, piece, sizeof(piece), 0, false);
        if (bytes > 0) {
            result.append(piece, bytes);
            if (on_token) {
                jstring chunk = env->NewStringUTF(std::string(piece, bytes).c_str());
                env->CallVoidMethod(listener, on_token, chunk);
                env->DeleteLocalRef(chunk);
                if (env->ExceptionCheck()) { env->ExceptionClear(); }
            }
        }
        g_completion_tokens++;
        // Do not decode beyond the configured context window after the final allowed token.
        if (i + 1 < limit) {
            llama_batch next_batch = llama_batch_get_one(&tok, 1);
            if (llama_decode(g_context, next_batch) != 0) {
                if (!g_cancel_requested.load(std::memory_order_relaxed)) {
                    result += "\n\n[DECODER_ERROR]";
                }
                break;
            }
        }
    }
    if (g_cancel_requested.load(std::memory_order_relaxed)) {
        result += "\n\n[GENERATION_STOPPED]";
    } else if (limit > 0 && g_completion_tokens >= limit) {
        result += (available_tokens <= requested_tokens)
            ? "\n\n[CONTEXT_LIMIT_REACHED]"
            : "\n\n[OUTPUT_LIMIT_REACHED]";
    }
    if (on_progress) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - generation_started).count();
        const int rate = elapsed > 0.0 ? (int)(g_completion_tokens / elapsed) : 0;
        std::string progress = "Generation complete: " + std::to_string(g_completion_tokens) +
            " tokens • " + std::to_string(rate) + " tok/s";
        jstring message = env->NewStringUTF(progress.c_str());
        env->CallVoidMethod(listener, on_progress, message);
        env->DeleteLocalRef(message);
        if (env->ExceptionCheck()) env->ExceptionClear();
    }
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_localai_chat_NativeLlama_getTokenStatsNative(JNIEnv* env, jobject) {
    jint values[4] = {(jint)g_prompt_tokens, (jint)g_completion_tokens,
        (jint)(g_prompt_tokens + g_completion_tokens), (jint)g_context_capacity};
    jintArray result = env->NewIntArray(4);
    if (result) env->SetIntArrayRegion(result, 0, 4, values);
    return result;
}

extern "C" JNIEXPORT void JNICALL
Java_com_localai_chat_NativeLlama_cancelNative(JNIEnv*, jobject) {
    g_cancel_requested.store(true, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_com_localai_chat_NativeLlama_resetCancelNative(JNIEnv*, jobject) {
    g_cancel_requested.store(false, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_com_localai_chat_NativeLlama_releaseNative(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_locked();
}
