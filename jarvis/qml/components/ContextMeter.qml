import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0

Rectangle {
    id: meter

    property int usedTokens: 0
    property int maxTokens: 8192
    property real ratio: 0.0
    property string summaryText: "0 / 8.2k tok"
    property var breakdown: ({ "system": 0, "objective": 0, "knowledge": 0, "history": 0 })

    readonly property color barColor: {
        if (ratio >= 0.88) return Theme.danger
        if (ratio >= 0.72) return Theme.warning
        return Theme.accent
    }

    implicitHeight: 26
    implicitWidth: row.implicitWidth + 18
    radius: Theme.radiusPill
    color: hoverArea.containsMouse ? Theme.bgHover : Theme.bgElevated
    border.width: 1
    border.color: Theme.borderSubtle

    Behavior on color {
        ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
    }

    RowLayout {
        id: row
        anchors.centerIn: parent
        spacing: 8

        Rectangle {
            width: 36
            height: 5
            radius: 3
            color: Theme.borderSubtle
            clip: true

            Rectangle {
                height: parent.height
                width: Math.max(2, Math.round(parent.width * Math.min(1.0, Math.max(0.0, meter.ratio))))
                radius: 3
                color: meter.barColor

                Behavior on width {
                    NumberAnimation { duration: Theme.animNormal; easing.type: Easing.OutCubic }
                }
            }
        }

        Text {
            textFormat: Text.PlainText
            text: meter.summaryText
            color: Theme.textSecondary
            font.family: Theme.fontMono
            font.pixelSize: Theme.fontSizeXs
        }
    }

    MouseArea {
        id: hoverArea
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: {
            if (detailsPopup.visible) {
                detailsPopup.close()
            } else {
                sizeList.model = AppState.contextSizeOptions()
                detailsPopup.open()
            }
        }
    }

    ToolTip.visible: hoverArea.containsMouse && !detailsPopup.visible
    ToolTip.delay: 400
    ToolTip.text: "Context: " + meter.summaryText + " (click for details)"

    Popup {
        id: detailsPopup
        objectName: "contextDetailsPopup"
        x: meter.width - width
        y: meter.height + 6
        width: 300
        padding: 12
        closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutsideParent

        background: Rectangle {
            radius: Theme.radiusMd
            color: Theme.bgElevated
            border.width: 1
            border.color: Theme.borderStrong
        }

        contentItem: ColumnLayout {
            spacing: 10

            RowLayout {
                Layout.fillWidth: true
                Text {
                    textFormat: Text.PlainText
                    text: "Context window"
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    font.weight: Font.DemiBold
                    Layout.fillWidth: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: Math.round(meter.ratio * 100) + "% used"
                    color: meter.barColor
                    font.family: Theme.fontMono
                    font.pixelSize: Theme.fontSizeXs
                }
            }

            // Where the tokens go
            Repeater {
                model: [
                    { key: "system", label: "System" },
                    { key: "objective", label: "Task & tools" },
                    { key: "knowledge", label: "Knowledge" },
                    { key: "history", label: "Chat history" }
                ]
                delegate: ColumnLayout {
                    id: breakdownRow
                    readonly property int tokens: (meter.breakdown || {})[modelData.key] || 0
                    Layout.fillWidth: true
                    spacing: 3

                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            textFormat: Text.PlainText
                            text: modelData.label
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                            Layout.fillWidth: true
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: breakdownRow.tokens + " tok"
                            color: Theme.textMuted
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                        }
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        height: 4
                        radius: 2
                        color: Theme.borderSubtle
                        Rectangle {
                            height: parent.height
                            radius: 2
                            color: Theme.accent
                            width: meter.maxTokens > 0
                                   ? Math.min(parent.width, parent.width * breakdownRow.tokens / meter.maxTokens)
                                   : 0
                        }
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true
                height: 1
                color: Theme.borderSubtle
            }

            Text {
                textFormat: Text.PlainText
                text: "Context size (reloads the model)"
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                font.weight: Font.DemiBold
            }

            Text {
                textFormat: Text.PlainText
                visible: sizeList.count === 0
                text: "No model loaded."
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
            }

            Flow {
                Layout.fillWidth: true
                spacing: 6

                Repeater {
                    id: sizeList
                    model: []
                    delegate: AbstractButton {
                        id: sizeBtn
                        readonly property bool tight: modelData.fitStatus !== "ok"
                        implicitHeight: 24
                        implicitWidth: sizeLabel.implicitWidth + 16
                        hoverEnabled: true
                        enabled: !modelData.current
                        onClicked: {
                            AppState.setContextLength(modelData.tokens)
                            detailsPopup.close()
                        }

                        ToolTip.visible: hovered && modelData.fitSummary.length > 0
                        ToolTip.delay: 300
                        ToolTip.text: modelData.fitSummary

                        background: Rectangle {
                            radius: Theme.radiusPill
                            color: modelData.current ? Theme.accentSoft : (sizeBtn.hovered ? Theme.bgHover : Theme.bgCanvas)
                            border.width: 1
                            border.color: modelData.current
                                          ? Theme.accent
                                          : (sizeBtn.tight ? Qt.alpha(Theme.warning, 0.6) : Theme.borderSubtle)
                        }
                        contentItem: Text {
                            textFormat: Text.PlainText
                            id: sizeLabel
                            text: modelData.label
                            color: modelData.current ? Theme.accent : (sizeBtn.tight ? Theme.warning : Theme.textSecondary)
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                }
            }

            Text {
                textFormat: Text.PlainText
                visible: sizeList.count > 0
                text: "Amber sizes may not fit in GPU memory."
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: 10
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }
    }
}
