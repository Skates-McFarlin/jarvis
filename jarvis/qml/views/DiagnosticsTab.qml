import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Flickable {
    contentWidth: width
    contentHeight: diagCol.implicitHeight + 12
    clip: true
    boundsBehavior: Flickable.StopAtBounds

    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

    ColumnLayout {
        id: diagCol
        width: parent.width
        spacing: 8

        // Active Model Switcher Section
        Text {
            textFormat: Text.PlainText
            visible: AppState.availableModels.length > 0
            text: "Active Model"
            color: Theme.textMuted
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeXs
            font.weight: Font.DemiBold
            Layout.fillWidth: true
        }

        Repeater {
            model: AppState.availableModels
            delegate: Rectangle {
                id: diagModelCard
                property bool confirmDelete: false
                Layout.fillWidth: true
                implicitHeight: modelCardCol.implicitHeight + 16
                radius: Theme.radiusSm
                color: modelData.active
                       ? Theme.accentSoft
                       : (modelCardMouse.containsMouse ? Theme.bgHover : Theme.bgElevated)
                border.width: 1
                border.color: modelData.active
                              ? Theme.accent
                              : (modelData.pending ? Theme.warning : Theme.borderSubtle)

                Behavior on color {
                    ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                }

                MouseArea {
                    id: modelCardMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        diagModelCard.confirmDelete = false
                        AppState.selectModel(modelData.id)
                    }
                }

                ColumnLayout {
                    id: modelCardCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 8
                    spacing: 3

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        Text {
                            textFormat: Text.PlainText
                            text: modelData.name
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            font.weight: modelData.active ? Font.DemiBold : Font.Medium
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }

                        PillBadge {
                            visible: modelData.active
                            text: "Active"
                            tone: "accent"
                        }

                        PillBadge {
                            visible: !modelData.active && modelData.pending
                            text: "Queued"
                            tone: "warning"
                        }

                        Rectangle {
                            visible: Boolean(modelData.canDelete)
                            implicitWidth: diagDelLabel.implicitWidth + 10
                            implicitHeight: 20
                            radius: 4
                            color: diagModelCard.confirmDelete
                                   ? Theme.danger
                                   : (diagDelMouse.containsMouse ? Qt.alpha(Theme.danger, 0.22) : Qt.alpha(Theme.danger, 0.12))
                            border.width: 1
                            border.color: Qt.alpha(Theme.danger, diagModelCard.confirmDelete ? 0.9 : 0.45)

                            Text {
                                textFormat: Text.PlainText
                                id: diagDelLabel
                                anchors.centerIn: parent
                                text: diagModelCard.confirmDelete ? "Confirm?" : "Remove"
                                color: diagModelCard.confirmDelete ? Theme.textOnAccent : Theme.danger
                                font.family: Theme.fontMono
                                font.pixelSize: 10
                                font.weight: Font.DemiBold
                            }

                            MouseArea {
                                id: diagDelMouse
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    if (diagModelCard.confirmDelete) {
                                        diagModelCard.confirmDelete = false
                                        AppState.deleteModel(modelData.id)
                                    } else {
                                        diagModelCard.confirmDelete = true
                                    }
                                }
                            }
                        }
                    }

                    Text {
                        textFormat: Text.PlainText
                        text: modelData.architecture + " · " + modelData.contextLength + " tok"
                              + (modelData.vision ? " · Vision" : "")
                              + (modelData.thinking ? " · Thinking" : "")
                        color: Theme.textMuted
                        font.family: Theme.fontMono
                        font.pixelSize: Theme.fontSizeXs
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }

                    Text {
                        textFormat: Text.PlainText
                        visible: modelData.fitLabel && modelData.fitLabel.length > 0
                        text: modelData.fitLabel
                        color: modelData.fitLevel === "warning" ? Theme.warning : Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                }
            }
        }

        Text {
            textFormat: Text.PlainText
            visible: AppState.activeModelTuning && AppState.activeModelTuning.modelId
            text: "Performance & MoE Tuning"
            color: Theme.textMuted
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeXs
            font.weight: Font.DemiBold
            Layout.topMargin: AppState.availableModels.length > 0 ? 6 : 0
            Layout.fillWidth: true
        }

        ModelTuningCard {
            Layout.fillWidth: true
        }

        Text {
            textFormat: Text.PlainText
            text: "Hardware & Runtime"
            color: Theme.textMuted
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeXs
            font.weight: Font.DemiBold
            Layout.topMargin: 6
            Layout.fillWidth: true
        }

        SmallButton {
            text: "Save a report for bug reports"
            onClicked: WorkspaceVM.requestDiagnosticsExport()
        }

        Repeater {
            model: WorkspaceVM.diagnosticsRows
            delegate: Rectangle {
                Layout.fillWidth: true
                implicitHeight: 36
                radius: Theme.radiusSm
                color: Theme.bgElevated

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 10
                    Text {
                        textFormat: Text.PlainText
                        text: modelData.label
                        color: Theme.textMuted
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        Layout.fillWidth: true
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: modelData.value
                        color: Theme.textPrimary
                        font.family: Theme.fontMono
                        font.pixelSize: Theme.fontSizeXs
                        elide: Text.ElideRight
                    }
                }
            }
        }
    }
}
