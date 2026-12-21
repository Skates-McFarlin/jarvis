import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

ColumnLayout {
    spacing: 10

    Text {
        textFormat: Text.PlainText
        visible: WorkspaceVM.interruptedRuns.length > 0
        text: "Cut off before it finished"
        color: Theme.textMuted
        font.family: Theme.fontSans
        font.pixelSize: Theme.fontSizeXs
        font.weight: Font.DemiBold
        Layout.fillWidth: true
    }

    ListView {
        visible: count > 0
        Layout.fillWidth: true
        Layout.preferredHeight: Math.min(contentHeight, 260)
        clip: true
        spacing: 6
        model: WorkspaceVM.interruptedRuns

        delegate: Rectangle {
            width: ListView.view.width
            height: cutCol.implicitHeight + 16
            radius: Theme.radiusSm
            color: Theme.bgElevated
            border.width: 1
            border.color: Qt.alpha(Theme.warning, 0.5)

            ColumnLayout {
                id: cutCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 8
                spacing: 4

                Text {
                    textFormat: Text.PlainText
                    text: modelData.title
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: modelData.detail
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
                RowLayout {
                    spacing: 6
                    SmallButton {
                        visible: modelData.canResume
                        text: "Resume"
                        tone: "primary"
                        onClicked: WorkspaceVM.resumeInterruptedRun(modelData.runId)
                    }
                    SmallButton {
                        visible: modelData.taskId >= 0
                        text: "Open chat"
                        onClicked: ChatVM.openConversation(modelData.taskId)
                    }
                    SmallButton {
                        text: "Dismiss"
                        onClicked: WorkspaceVM.dismissInterruptedRun(modelData.runId)
                    }
                }
            }
        }
    }

    ListView {
            Layout.fillWidth: true
        Layout.fillHeight: true
        clip: true
        spacing: 6
        model: WorkspaceVM.tasks

        delegate: Rectangle {
            width: ListView.view.width
            height: 54
            radius: Theme.radiusSm
            color: taskMouse.containsMouse ? Theme.bgHover : Theme.bgElevated

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 8
                spacing: 2

                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        textFormat: Text.PlainText
                        text: modelData.goal
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    PillBadge {
                        text: modelData.status
                        tone: modelData.status === "completed" ? "success" : (modelData.status === "waiting" ? "warning" : "accent")
                    }
                }

                Text {
                    textFormat: Text.PlainText
                    text: "@" + modelData.role + " · #" + modelData.taskId
                    color: Theme.textMuted
                    font.family: Theme.fontMono
                    font.pixelSize: Theme.fontSizeXs
                }
            }

            MouseArea {
                id: taskMouse
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: ChatVM.openConversation(modelData.taskId)
            }
        }
    }
}
