plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.serialization")
    id("org.jetbrains.kotlin.plugin.compose")
}

val roleplaiVersion = providers.gradleProperty("roleplaiVersion").orElse("0.1.0-alpha.1").get()
val versionParts = Regex("""^(\d+)\.(\d+)\.(\d+)(?:-alpha\.(\d+))?$""").matchEntire(roleplaiVersion)
    ?: throw GradleException("Invalid RoleplAI pre-release version: $roleplaiVersion")
val versionCodeValue = versionParts.groupValues[1].toInt() * 1_000_000 +
    versionParts.groupValues[2].toInt() * 10_000 +
    versionParts.groupValues[3].toInt() * 100 +
    (versionParts.groupValues[4].toIntOrNull() ?: 99)

android {
    namespace = "com.dhanzwh.roleplai"
    compileSdk = 35
    ndkVersion = "26.3.11579264"

    defaultConfig {
        applicationId = "com.dhanzwh.roleplai"
        minSdk = 26
        targetSdk = 35
        versionCode = versionCodeValue
        versionName = roleplaiVersion

        ndk { abiFilters += "arm64-v8a" }

        externalNativeBuild {
            cmake {
                cppFlags += "-std=c++20"
                arguments += "-DANDROID_STL=c++_shared"
            }
        }
    }

    buildFeatures { compose = true }
    androidResources { noCompress += listOf("tflite", "bin", "litertlm") }


    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    packaging {
        jniLibs { useLegacyPackaging = false }
        resources { excludes += setOf("META-INF/DEPENDENCIES", "META-INF/LICENSE*", "META-INF/NOTICE*") }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }
    kotlin {
        compilerOptions {
            jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21)
        }
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.01.00"))
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.21.0")
    implementation("com.google.ai.edge.litert:litert-ynnpack:2.5.0")
    implementation("com.google.ai.edge.litert:litert-gpu:2.5.0") {
        exclude(group = "com.google.ai.edge.litert", module = "litert")
    }
    debugImplementation("androidx.compose.ui:ui-tooling")
}
