import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "components"
import "views"
import "overlays"

ApplicationWindow {
    id: root

    visible: true
    width: 1180
    height: 760
    minimumWidth: 460
    minimumHeight: 520
    flags: Qt.Window | Qt.FramelessWindowHint
    title: AppState.windowTitle
    color: Theme.bgCanvas

    readonly property bool isCompactWidth: width < Theme.compactBreakpoint
    readonly property bool isMaximized: visibility === Window.Maximized

    Binding {
        target: Theme
        property: "mode"
        value: AppState.themeMode
    }

    onWidthChanged: {
        if (width < Theme.compactBreakpoint && AppState.sidebarOpen) {
            AppState.setSidebarOpen(false)
        }
    }

    // Global keyboard shortcuts
    Shortcut {
        sequence: "Ctrl+K"
        onActivated: OverlayVM.togglePalette()
    }
    Shortcut {
        sequence: "Ctrl+N"
        onActivated: ChatVM.startNewConversation()
    }
    Shortcut {
        sequence: "Ctrl+Shift+F9"
        autoRepeat: false // holding the keys must not start and send at once
        onActivated: OverlayVM.triggerVoiceHud()
    }
    Shortcut {
        sequence: "Ctrl+Alt+Shift+S"
        onActivated: OverlayVM.triggerScreenCapture()
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ------------------------------------------------------------------
        // Responsive Top Header Bar (zero clipped labels at 500px..1600px)
        // ------------------------------------------------------------------
        Rectangle {
            id: headerBar
            objectName: "headerBar"
            Layout.fillWidth: true
            Layout.preferredHeight: Theme.headerHeight
            color: Theme.bgSidebar

            // Every tooltip shares this one. Source names in it must not render as HTML.
            Component.onCompleted: ToolTip.toolTip.contentItem.textFormat = Text.PlainText

            // Frameless window drag-to-move and double-click maximize/restore
            DragHandler {
                id: windowDragHandler
                target: null
                onActiveChanged: {
                    if (active) {
                        root.startSystemMove()
                    }
                }
            }
            TapHandler {
                onDoubleTapped: {
                    if (root.isMaximized) {
                        root.showNormal()
                    } else {
                        root.showMaximized()
                    }
                }
            }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 10
                spacing: 8

                // Left sidebar toggle
                IconButton {
                    iconName: "sidebar"
                    active: AppState.sidebarOpen
                    tooltipText: AppState.sidebarOpen ? "Hide history" : "Show history"
                    onClicked: AppState.toggleSidebar()
                }

                // Active conversation title
                Text {
                    textFormat: Text.PlainText
                    text: ChatVM.activeTitle
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeTitle
                    font.weight: Font.DemiBold
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                    Layout.minimumWidth: 60
                }

                // Responsive layout mode switcher:
                // >= 720px: 3-way Compact | Standard | Expanded segmented control
                // <  720px: single compact layout-cycle icon button (never clips)
                Rectangle {
                    visible: !root.isCompactWidth
                    implicitHeight: 28
                    implicitWidth: segRow.implicitWidth + 6
                    radius: Theme.radiusSm
                    color: Theme.bgCanvas
                    border.width: 1
                    border.color: Theme.borderSubtle

                    RowLayout {
                        id: segRow
                        anchors.centerIn: parent
                        spacing: 2

                        Repeater {
                            model: [
                                { id: "compact", label: "Compact" },
                                { id: "standard", label: "Standard" },
                                { id: "expanded", label: "Expanded" }
                            ]
                            delegate: AbstractButton {
                                id: segBtn
                                readonly property bool selected: AppState.layoutMode === modelData.id
                                implicitHeight: 22
                                implicitWidth: segTxt.implicitWidth + 14
                                hoverEnabled: true
                                onClicked: AppState.setLayoutMode(modelData.id)

                                background: Rectangle {
                                    radius: Theme.radiusSm - 2
                                    color: segBtn.selected ? Theme.bgElevated : (segBtn.hovered ? Theme.bgHover : "transparent")
                                    Behavior on color {
                                        ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                                    }
                                }
                                contentItem: Text {
                                    textFormat: Text.PlainText
                                    id: segTxt
                                    text: modelData.label
                                    color: segBtn.selected ? Theme.textPrimary : Theme.textMuted
                                    font.family: Theme.fontSans
                                    font.pixelSize: Theme.fontSizeXs
                                    font.weight: segBtn.selected ? Font.DemiBold : Font.Normal
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                        }
                    }
                }

                IconButton {
                    visible: root.isCompactWidth
                    iconName: "layout"
                    tooltipText: "Cycle layout (" + AppState.layoutMode + ")"
                    onClicked: AppState.cycleLayoutMode()
                }

                // 4K Context Meter pill (visible at Standard & Expanded widths)
                ContextMeter {
                    visible: root.width >= 820
                    usedTokens: AppState.contextUsedTokens
                    maxTokens: AppState.contextMaxTokens
                    ratio: AppState.contextUsageRatio
                    summaryText: AppState.contextSummary
                    breakdown: AppState.contextBreakdown
                }

                // Model & Hardware Pill (visible at Expanded / wide Standard)
                PillBadge {
                    visible: root.width >= 1040
                    text: AppState.modelPillText
                    iconName: "cpu"
                    tone: AppState.isStreaming ? "accent" : "neutral"
                    monospace: true
                    clickable: true
                    tooltipText: "Switch model & Diagnostics — " + AppState.modelPillText
                    onClicked: AppState.openWorkspaceTab("diagnostics")
                }

                // Active Harness Tier badge (Compact / Expanded)
                PillBadge {
                    objectName: "harnessTierBadge"
                    visible: root.width >= 960
                    text: AppState.harnessTierLabel
                    tone: AppState.harnessTier === "expanded" ? "accent" : "neutral"
                    clickable: true
                    tooltipText: "Harness Tier: " + AppState.harnessBadgeText + " (click to configure)"
                    onClicked: AppState.openWorkspaceTab("diagnostics")
                }

                // Command Palette button (Ctrl+K)
                IconButton {
                    iconName: "command"
                    tooltipText: "Command Palette (Ctrl+K)"
                    onClicked: OverlayVM.togglePalette()
                }

                // Frameless window chrome controls (Minimize, Maximize/Restore, Close)
                Rectangle {
                    Layout.preferredWidth: 1
                    Layout.preferredHeight: 16
                    color: Theme.borderSubtle
                }

                IconButton {
                    objectName: "winMinimizeBtn"
                    iconName: "minimize"
                    iconSize: 13
                    buttonSize: 26
                    tooltipText: "Minimize"
                    onClicked: root.showMinimized()
                }

                IconButton {
                    objectName: "winMaximizeBtn"
                    iconName: "maximize"
                    iconSize: 13
                    buttonSize: 26
                    tooltipText: root.isMaximized ? "Restore" : "Maximize"
                    onClicked: root.isMaximized ? root.showNormal() : root.showMaximized()
                }

                IconButton {
                    objectName: "winCloseBtn"
                    iconName: "close"
                    iconSize: 13
                    buttonSize: 26
                    tooltipText: "Close"
                    onClicked: root.close()
                }
            }

            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                height: 1
                color: Theme.borderSubtle
            }
        }

        // Transient status / toast banner
        Rectangle {
            visible: AppState.bannerText.length > 0
            Layout.fillWidth: true
            Layout.preferredHeight: 32
            color: AppState.bannerTone === "danger"
                   ? Theme.dangerSoft
                   : (AppState.bannerTone === "warning" ? Theme.warningSoft : Theme.accentSoft)

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14
                anchors.rightMargin: 10
                spacing: 8

                Text {
                    textFormat: Text.PlainText
                    text: AppState.bannerText
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }

                IconButton {
                    iconName: "close"
                    iconSize: 12
                    buttonSize: 22
                    onClicked: AppState.clearBanner()
                }
            }
        }

        // ------------------------------------------------------------------
        // Main Workspace Body
        // ------------------------------------------------------------------
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true

            RowLayout {
                anchors.fill: parent
                spacing: 0

                // Docked Left History Sidebar (>= 720px)
                Sidebar {
                    id: dockedSidebar
                    objectName: "dockedSidebar"
                    isOverlay: false
                    visible: !root.isCompactWidth && (AppState.sidebarOpen || width > 0)
                    Layout.minimumWidth: 0
                    Layout.preferredWidth: (!root.isCompactWidth && AppState.sidebarOpen) ? AppState.sidebarWidth : 0
                    Layout.fillHeight: true
                    clip: true

                    Behavior on Layout.preferredWidth {
                        enabled: !sidebarSplitter.dragging
                        NumberAnimation { duration: Theme.animNormal; easing.type: Easing.OutCubic }
                    }
                }

                PanelSplitter {
                    id: sidebarSplitter
                    visible: !root.isCompactWidth && AppState.sidebarOpen
                    Layout.fillHeight: true
                    direction: 1
                    panelWidth: AppState.sidebarWidth
                    onResized: (w) => AppState.setSidebarWidth(w)
                    onFinished: AppState.savePanelWidths()
                }

                // Center Conversation Column (Stream + Floating Composer Dock)
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 0

                    ChatStream {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                    }

                    ComposerDock {
                        Layout.fillWidth: true
                        compactMode: root.isCompactWidth
                        onOpenModelDiagnostics: AppState.openWorkspaceTab("diagnostics")
                        onOpenCommandPalette: OverlayVM.openPalette()
                    }
                }

                PanelSplitter {
                    id: drawerSplitter
                    visible: AppState.drawerOpen
                    Layout.fillHeight: true
                    direction: -1
                    panelWidth: rightDrawer.width
                    onResized: (w) => AppState.setDrawerWidth(w)
                    onFinished: AppState.savePanelWidths()
                }

                // Right Workspace Drawer (animated 140ms OutCubic)
                WorkspaceDrawer {
                    id: rightDrawer
                    objectName: "rightDrawer"
                    visible: AppState.drawerOpen || width > 0
                    Layout.minimumWidth: 0
                    // The width the user chose, narrowed when the window cannot fit it beside the chat.
                    // In a narrow window the Artifacts pane takes the chat's place instead of sharing the space.
                    Layout.preferredWidth: AppState.drawerOpen && AppState.activeWorkspaceTab === "artifacts" && root.isCompactWidth
                                           ? root.width - Theme.railWidth
                                           : AppState.drawerOpen
                                           ? Math.max(240, Math.min(AppState.drawerWidth,
                                                                    root.width - dockedSidebar.width - Theme.railWidth - 360))
                                           : 0
                    Layout.fillHeight: true

                    Behavior on Layout.preferredWidth {
                        enabled: !drawerSplitter.dragging
                        NumberAnimation { duration: Theme.animNormal; easing.type: Easing.OutCubic }
                    }
                }

                // Far-right 44px slim Workspace Icon Rail
                WorkspaceRail {
                    Layout.fillHeight: true
                }
            }

            // Slide-over Sidebar Drawer when width < 720px
            Rectangle {
                visible: root.isCompactWidth && AppState.sidebarOpen
                anchors.fill: parent
                color: Theme.bgBackdrop
                z: 40

                MouseArea {
                    anchors.fill: parent
                    onClicked: AppState.setSidebarOpen(false)
                }

                Sidebar {
                    isOverlay: true
                    width: Math.min(Theme.sidebarWidth, parent.width - 48)
                    height: parent.height
                    x: 0
                    onCloseRequested: AppState.setSidebarOpen(false)
                }
            }
        }
    }

    // Frameless edge & corner resize handles (disabled while maximized)
    Item {
        visible: !root.isMaximized
        anchors.fill: parent
        z: 90

        readonly property int grip: 5

        MouseArea {
            anchors { left: parent.left; right: parent.right; top: parent.top; leftMargin: parent.grip; rightMargin: parent.grip }
            height: parent.grip
            cursorShape: Qt.SizeVerCursor
            onPressed: root.startSystemResize(Qt.TopEdge)
        }
        MouseArea {
            anchors { left: parent.left; right: parent.right; bottom: parent.bottom; leftMargin: parent.grip; rightMargin: parent.grip }
            height: parent.grip
            cursorShape: Qt.SizeVerCursor
            onPressed: root.startSystemResize(Qt.BottomEdge)
        }
        MouseArea {
            anchors { top: parent.top; bottom: parent.bottom; left: parent.left; topMargin: parent.grip; bottomMargin: parent.grip }
            width: parent.grip
            cursorShape: Qt.SizeHorCursor
            onPressed: root.startSystemResize(Qt.LeftEdge)
        }
        MouseArea {
            anchors { top: parent.top; bottom: parent.bottom; right: parent.right; topMargin: parent.grip; bottomMargin: parent.grip }
            width: parent.grip
            cursorShape: Qt.SizeHorCursor
            onPressed: root.startSystemResize(Qt.RightEdge)
        }
        MouseArea {
            anchors { left: parent.left; top: parent.top }
            width: parent.grip * 2; height: parent.grip * 2
            cursorShape: Qt.SizeFDiagCursor
            onPressed: root.startSystemResize(Qt.TopEdge | Qt.LeftEdge)
        }
        MouseArea {
            anchors { right: parent.right; top: parent.top }
            width: parent.grip * 2; height: parent.grip * 2
            cursorShape: Qt.SizeBDiagCursor
            onPressed: root.startSystemResize(Qt.TopEdge | Qt.RightEdge)
        }
        MouseArea {
            anchors { left: parent.left; bottom: parent.bottom }
            width: parent.grip * 2; height: parent.grip * 2
            cursorShape: Qt.SizeBDiagCursor
            onPressed: root.startSystemResize(Qt.BottomEdge | Qt.LeftEdge)
        }
        MouseArea {
            anchors { right: parent.right; bottom: parent.bottom }
            width: parent.grip * 2; height: parent.grip * 2
            cursorShape: Qt.SizeFDiagCursor
            onPressed: root.startSystemResize(Qt.BottomEdge | Qt.RightEdge)
        }
    }

    // Subtle 1px outer frame border when not maximized
    Rectangle {
        visible: !root.isMaximized
        anchors.fill: parent
        color: "transparent"
        border.width: 1
        border.color: Theme.borderSubtle
        z: 95
    }

    // Centered Command Palette Overlay (Ctrl+K)
    CommandPalette {}

    // Floating always-on-top translucent Voice / Vision HUD Window
    VoiceHudWindow {}

    // Ask about the app in front, from anywhere
    QuickOverlayWindow {}
}
