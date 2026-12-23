import QtQuick
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Rectangle {
    id: rail

    implicitWidth: Theme.railWidth
    width: Theme.railWidth
    color: Theme.bgSidebar

    // Subtle left hairline
    Rectangle {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.left: parent.left
        width: 1
        color: Theme.borderSubtle
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.topMargin: 10
        anchors.bottomMargin: 10
        spacing: 6

        Repeater {
            model: [
                { id: "knowledge", icon: "knowledge", tip: "Knowledge & Citations" },
                { id: "memory", icon: "memory", tip: "Persistent Memory" },
                { id: "tasks", icon: "tasks", tip: "Tasks & Agent Runs" },
                { id: "artifacts", icon: "artifacts", tip: "Artifacts: Diffs, Drafts & Lists" },
                { id: "agent", icon: "code", tip: "Coding Agent: Chrome, MCP, Processes & Sessions" },
                { id: "diagnostics", icon: "diagnostics", tip: "Hardware & Diagnostics" }
            ]

            delegate: Item {
                Layout.alignment: Qt.AlignHCenter
                width: 34
                height: 34

                readonly property bool isActive: AppState.drawerOpen && AppState.activeWorkspaceTab === modelData.id

                // Active indicator pill on right edge
                Rectangle {
                    visible: isActive
                    width: 3
                    height: 18
                    radius: 2
                    color: Theme.accent
                    anchors.right: parent.right
                    anchors.rightMargin: -4
                    anchors.verticalCenter: parent.verticalCenter
                }

                IconButton {
                    anchors.centerIn: parent
                    iconName: modelData.icon
                    iconSize: 16
                    buttonSize: 32
                    active: isActive
                    tooltipText: modelData.tip
                    onClicked: AppState.openWorkspaceTab(modelData.id)
                }

                // Pending approvals badge dot on the Artifacts icon
                Rectangle {
                    visible: modelData.id === "artifacts" && WorkspaceVM.pendingApprovalCount > 0
                    width: 8
                    height: 8
                    radius: 4
                    color: Theme.warning
                    anchors.top: parent.top
                    anchors.right: parent.right
                    anchors.topMargin: 3
                    anchors.rightMargin: 3
                }
            }
        }

        Item { Layout.fillHeight: true }

        // Theme cycle icon button at bottom of rail
        IconButton {
            Layout.alignment: Qt.AlignHCenter
            iconName: AppState.themeMode === "dark" ? "moon" : (AppState.themeMode === "light" ? "sun" : "contrast")
            iconSize: 15
            buttonSize: 32
            tooltipText: "Cycle theme (" + AppState.themeMode + ")"
            onClicked: AppState.cycleThemeMode()
        }
    }
}
