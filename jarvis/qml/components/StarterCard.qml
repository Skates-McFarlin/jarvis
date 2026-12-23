import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0

// One clickable way to start, on the empty chat.
AbstractButton {
    id: card

    property string iconName: "sparkle"
    property string note: ""

    implicitHeight: 52
    hoverEnabled: true
    Accessible.name: text
    Accessible.description: note

    background: Rectangle {
        radius: Theme.radiusMd
        color: card.hovered || card.activeFocus ? Theme.bgHover : Theme.bgElevated
        border.width: 1
        border.color: card.activeFocus ? Theme.accent : Theme.borderSubtle
    }
    contentItem: RowLayout {
        spacing: 12
        LucideIcon {
            Layout.leftMargin: 14
            name: card.iconName
            size: 16
            color: Theme.accent
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.rightMargin: 12
            spacing: 1
            Text {
                textFormat: Text.PlainText
                text: card.text
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
                font.weight: Font.Medium
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            Text {
                textFormat: Text.PlainText
                text: card.note
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }
    }
}
