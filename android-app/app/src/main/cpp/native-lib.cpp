#include <jni.h>
#include <android/log.h>
#include <fcntl.h>
#include <unistd.h>
#include <string>
#include <stdexcept>
#include <vector>
#include "node.h"

namespace {
constexpr const char* TAG = "RoleplAI-Node";

std::string to_string(JNIEnv* env, jstring value) {
    if (!value) return {};
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (!chars) return {};
    std::string result(chars);
    env->ReleaseStringUTFChars(value, chars);
    return result;
}
}

extern "C" JNIEXPORT jint JNICALL
Java_com_dhanzwh_roleplai_NativeNode_startNode(
    JNIEnv* env,
    jobject,
    jobjectArray arguments,
    jstring log_path
) {
    int log_fd = -1;
    try {
        const std::string path = to_string(env, log_path);
        if (!path.empty()) {
            log_fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
            if (log_fd >= 0) {
                dup2(log_fd, STDOUT_FILENO);
                dup2(log_fd, STDERR_FILENO);
                close(log_fd);
            }
        }

        const jsize count = env->GetArrayLength(arguments);
        if (count < 2) throw std::runtime_error("Node arguments must include the bootstrap file.");
        std::vector<std::string> storage;
        storage.reserve(static_cast<size_t>(count));
        for (jsize i = 0; i < count; ++i) {
            auto item = static_cast<jstring>(env->GetObjectArrayElement(arguments, i));
            storage.push_back(to_string(env, item));
            env->DeleteLocalRef(item);
        }
        std::vector<char*> argv;
        argv.reserve(storage.size() + 1);
        for (auto& item : storage) argv.push_back(item.data());
        argv.push_back(nullptr);
        return node::Start(static_cast<int>(count), argv.data());
    } catch (const std::exception& error) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Native Node startup failed: %s", error.what());
        jclass exception = env->FindClass("java/lang/IllegalStateException");
        if (exception && !env->ExceptionCheck()) env->ThrowNew(exception, error.what());
        return -1;
    }
}
