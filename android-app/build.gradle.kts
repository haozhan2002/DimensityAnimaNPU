buildscript {
    repositories {
        google()
        mavenCentral()
    }
    dependencies {
        // Override AGP 9 built-in Kotlin to 2.4.21 to match LiteRT 2.5.0 Kotlin 2.4 metadata
        classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.4.21")
    }
}

plugins {
    id("com.android.application") version "9.1.1" apply false
}
