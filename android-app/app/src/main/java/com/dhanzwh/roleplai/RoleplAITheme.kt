package com.dhanzwh.roleplai

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val RoleplAIColors = darkColorScheme(
    primary = Color(0xFFF1A2C8),
    onPrimary = Color(0xFF351326),
    secondary = Color(0xFFC1A6F5),
    onSecondary = Color(0xFF24163B),
    tertiary = Color(0xFF91D8CC),
    background = Color(0xFF100B13),
    onBackground = Color(0xFFF4ECF4),
    surface = Color(0xFF19121D),
    onSurface = Color(0xFFF4ECF4),
    surfaceVariant = Color(0xFF2A202F),
    onSurfaceVariant = Color(0xFFD1C2D4),
    outline = Color(0xFF62546A),
    error = Color(0xFFFF8C9B)
)

@Composable
fun RoleplAITheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = RoleplAIColors,
        content = content
    )
}
