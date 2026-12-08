import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0

Rectangle {
    id: pill

    property string text: ""
    property string iconName: ""
    property string tone: "neutral" // "neutral" | "accent" | "success" | "warning" | "danger"
    property bool clickable: false
    property string tooltipText: ""
    property bool monospace: false

    signal clicked()

    implicitHeight: 24
    implicitWidth: Math.min(260, row.implicitWidth + 16)
    radius: Theme.radiusPill

    readonly property color fgColor: {
        if (tone === "accent") return Theme.accent
        if (tone === "success") return Theme.success
        if (tone === "warning") return Theme.warning
        if (tone === "danger") return Theme.danger
        return Theme.textSecondary
    }

    readonly property color bgBase: {
        if (tone === "accent") return Theme.accentSoft
        if (tone === "success") return Theme.successSoft
        if (tone === "warning") return Theme.warningSoft
        if (tone === "danger") return Theme.dangerSoft
        return Theme.bgElevated
    }

    color: (clickable && mouseArea.containsMouse) ? Theme.bgHover : bgBase
    border.width: 1
    border.color: tone === "neutral" ? Theme.borderSubtle : Qt.alpha(fgColor, 0.35)

    Behavior on color {
        ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
    }

    RowLayout {
        id: row
        anchors.centerIn: parent
        spacing: 5

        LucideIcon {
            visible: pill.iconName.length > 0
            name: pill.iconName
            size: 12
            color: pill.fgColor
        }

        Text {
            textFormat: Text.PlainText
            text: pill.text
            color: pill.fgColor
            font.family: pill.monospace ? Theme.fontMono : Theme.fontSans
            font.pixelSize: Theme.fontSizeXs
            font.weight: Font.Medium
            elide: Text.ElideRight
            Layout.maximumWidth: 220
        }
    }

    MouseArea {
        id: mouseArea
        anchors.fill: parent
        hoverEnabled: true
        enabled: pill.clickable || pill.tooltipText.length > 0
        cursorShape: pill.clickable ? Qt.PointingHandCursor : Qt.ArrowCursor
        onClicked: {
            if (pill.clickable) pill.clicked()
        }
    }

    ToolTip.visible: mouseArea.containsMouse && pill.tooltipText.length > 0
    ToolTip.delay: 350
    ToolTip.text: pill.tooltipText
}
