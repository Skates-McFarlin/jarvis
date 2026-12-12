import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0

// One choice in a popup list, with a tick when it is the current one.
AbstractButton {
    id: row

    property string iconName: ""
    property bool selected: false

    implicitHeight: 28
    hoverEnabled: true

    background: Rectangle {
        radius: Theme.radiusSm
        color: row.hovered ? Theme.bgHover : "transparent"
    }
    contentItem: RowLayout {
        spacing: 8

        LucideIcon {
            Layout.leftMargin: 6
            name: row.selected ? "check" : (row.iconName || "check")
            size: 13
            color: row.selected ? Theme.accent : Theme.textMuted
            opacity: row.selected || row.iconName.length > 0 ? 1 : 0
        }
        Text {
            textFormat: Text.PlainText
            text: row.text
            color: Theme.textPrimary
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeSm
            elide: Text.ElideRight
            Layout.fillWidth: true
            Layout.rightMargin: 6
        }
    }
}
