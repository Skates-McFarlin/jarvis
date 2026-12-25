import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0

// One line of a PanelMenu, with an optional icon.
MenuItem {
    id: item

    property string iconName: ""
    property color textColor: Theme.textPrimary

    implicitHeight: 30
    leftPadding: 8
    rightPadding: 8
    Accessible.name: text

    background: Rectangle {
        radius: Theme.radiusSm
        color: item.highlighted ? Theme.bgHover : "transparent"
    }
    contentItem: RowLayout {
        spacing: 8

        Item {
            implicitWidth: 14
            implicitHeight: 14
            LucideIcon {
                visible: item.iconName.length > 0
                name: item.iconName
                size: 14
                color: item.enabled ? item.textColor : Theme.textMuted
            }
        }
        Text {
            textFormat: Text.PlainText
            text: item.text
            color: item.enabled ? item.textColor : Theme.textMuted
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeSm
            elide: Text.ElideRight
            Layout.fillWidth: true
        }
    }
}
