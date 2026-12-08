import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0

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
    }

    ToolTip.visible: hoverArea.containsMouse
    ToolTip.delay: 250
    ToolTip.text: {
        var b = meter.breakdown || {}
        return "Context Budget (" + meter.summaryText + ")\n"
            + "System: " + (b.system || 0) + " tok\n"
            + "Objective: " + (b.objective || 0) + " tok\n"
            + "Knowledge: " + (b.knowledge || 0) + " tok\n"
            + "History: " + (b.history || 0) + " tok"
    }
}
