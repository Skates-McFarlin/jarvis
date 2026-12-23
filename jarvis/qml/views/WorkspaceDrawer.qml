import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Rectangle {
    id: drawer

    color: Theme.bgSidebar
    clip: true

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
        anchors.margins: 12
        spacing: 10

        // Drawer header
        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            Text {
                textFormat: Text.PlainText
                text: {
                    if (AppState.activeWorkspaceTab === "knowledge") return "Knowledge"
                    if (AppState.activeWorkspaceTab === "memory") return "Memory"
                    if (AppState.activeWorkspaceTab === "tasks") return "Tasks"
                    if (AppState.activeWorkspaceTab === "artifacts") return "Artifacts"
                    if (AppState.activeWorkspaceTab === "agent") return "Coding agent"
                    return "Diagnostics"
                }
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeTitle
                font.weight: Font.DemiBold
                Layout.fillWidth: true
                elide: Text.ElideRight
            }

            IconButton {
                iconName: "refresh"
                iconSize: 14
                buttonSize: 26
                tooltipText: "Refresh"
                onClicked: {
                    WorkspaceVM.refreshAll()
                    if (AppState.activeWorkspaceTab === "agent") CodingVM.refresh()
                }
            }

            IconButton {
                iconName: "close"
                iconSize: 14
                buttonSize: 26
                tooltipText: "Close drawer"
                onClicked: AppState.setDrawerOpen(false)
            }
        }


        KnowledgeTab {
            visible: AppState.activeWorkspaceTab === "knowledge"
            Layout.fillWidth: true
            Layout.fillHeight: true
        }

        MemoryTab {
            visible: AppState.activeWorkspaceTab === "memory"
            Layout.fillWidth: true
            Layout.fillHeight: true
        }

        TasksTab {
            visible: AppState.activeWorkspaceTab === "tasks"
            Layout.fillWidth: true
            Layout.fillHeight: true
        }

        ArtifactsPane {
            objectName: "artifactsPane"
            visible: AppState.activeWorkspaceTab === "artifacts"
            Layout.fillWidth: true
            Layout.fillHeight: true
        }

        AgentTab {
            objectName: "agentTab"
            visible: AppState.activeWorkspaceTab === "agent"
            Layout.fillWidth: true
            Layout.fillHeight: true
        }

        DiagnosticsTab {
            visible: AppState.activeWorkspaceTab === "diagnostics"
            Layout.fillWidth: true
            Layout.fillHeight: true
        }
    }
}
