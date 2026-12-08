pragma Singleton
import QtQuick

QtObject {
    id: theme

    property string mode: "dark" // "dark" | "light" | "high_contrast"

    readonly property bool isDark: mode === "dark"
    readonly property bool isLight: mode === "light"
    readonly property bool isHighContrast: mode === "high_contrast"

    // 4-step tonal elevation surfaces
    readonly property color bgCanvas: isHighContrast ? "#000000" : (isLight ? "#F8FAFC" : "#0D0F12")
    readonly property color bgSidebar: isHighContrast ? "#0A0A0A" : (isLight ? "#F1F5F9" : "#14171C")
    readonly property color bgElevated: isHighContrast ? "#141414" : (isLight ? "#FFFFFF" : "#1B1F26")
    readonly property color bgHover: isHighContrast ? "#242424" : (isLight ? "#E2E8F0" : "#232933")
    readonly property color bgSelected: isHighContrast ? "#1D4ED8" : (isLight ? "#DBEAFE" : "#1E293B")
    readonly property color bgUserBubble: isHighContrast ? "#1A1A2E" : (isLight ? "#EFF6FF" : "#172033")
    readonly property color bgCodeHeader: isHighContrast ? "#1F1F1F" : (isLight ? "#F1F5F9" : "#161A20")
    readonly property color bgBackdrop: isHighContrast ? "#B3000000" : (isLight ? "#660F172A" : "#9905070A")

    // Hairline borders (used sparingly)
    readonly property color borderSubtle: isHighContrast ? "#FFFFFF" : (isLight ? "#E2E8F0" : "#262C36")
    readonly property color borderStrong: isHighContrast ? "#FFFF00" : (isLight ? "#CBD5E1" : "#333C4A")

    // Accent & semantic tones
    readonly property color accent: isHighContrast ? "#60A5FA" : "#3B82F6"
    readonly property color accentHover: isHighContrast ? "#93C5FD" : "#2563EB"
    readonly property color accentSoft: isHighContrast ? "#1E3A8A" : (isLight ? "#DBEAFE" : "#172554")
    readonly property color textOnAccent: "#FFFFFF"

    readonly property color success: isHighContrast ? "#4ADE80" : (isLight ? "#15803D" : "#22C55E")
    readonly property color successSoft: isHighContrast ? "#052E16" : (isLight ? "#DCFCE7" : "#0F291A")
    readonly property color warning: isHighContrast ? "#FACC15" : (isLight ? "#B45309" : "#F59E0B")
    readonly property color warningSoft: isHighContrast ? "#422006" : (isLight ? "#FEF3C7" : "#2B2110")
    readonly property color danger: isHighContrast ? "#F87171" : (isLight ? "#B91C1C" : "#EF4444")
    readonly property color dangerSoft: isHighContrast ? "#450A0A" : (isLight ? "#FEE2E2" : "#2C1517")

    // Text hierarchy
    readonly property color textPrimary: isHighContrast ? "#FFFFFF" : (isLight ? "#0F172A" : "#F1F5F9")
    readonly property color textSecondary: isHighContrast ? "#E2E8F0" : (isLight ? "#475569" : "#94A3B8")
    readonly property color textMuted: isHighContrast ? "#CBD5E1" : (isLight ? "#64748B" : "#64748B")

    // Typography
    readonly property string fontSans: "Segoe UI Variable"
    readonly property string fontSansFallback: "Segoe UI"
    readonly property string fontMono: "Cascadia Code"
    readonly property string fontMonoFallback: "JetBrains Mono"

    readonly property int fontSizeXs: 11
    readonly property int fontSizeSm: 12
    readonly property int fontSizeBody: 14
    readonly property int fontSizeTitle: 16
    readonly property int fontSizeHeading: 20
    readonly property real bodyLineHeight: 1.55

    // Layout & spacing tokens
    readonly property int streamMaxWidth: 740
    readonly property int sidebarWidth: 264
    readonly property int railWidth: 44
    readonly property int drawerWidth: 340
    readonly property int headerHeight: 46
    readonly property int compactBreakpoint: 720

    readonly property int radiusSm: 6
    readonly property int radiusMd: 10
    readonly property int radiusLg: 14
    readonly property int radiusPill: 999

    // Motion tokens
    readonly property int animFast: 100
    readonly property int animNormal: 140
}
