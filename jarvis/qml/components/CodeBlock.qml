import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0

Rectangle {
    id: root

    property string language: "text"
    property string rawText: ""
    property string htmlBody: ""

    signal copyRequested(string text)

    implicitHeight: col.implicitHeight
    radius: Theme.radiusMd
    color: Theme.bgElevated
    border.width: 1
    border.color: Theme.borderSubtle
    clip: true

    ColumnLayout {
        id: col
        anchors.left: parent.left
        anchors.right: parent.right
        spacing: 0

        // Code block header bar
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 32
            color: Theme.bgCodeHeader

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 8
                spacing: 8

                Text {
                    textFormat: Text.PlainText
                    text: root.language ? root.language : "code"
                    color: Theme.textSecondary
                    font.family: Theme.fontMono
                    font.pixelSize: Theme.fontSizeXs
                    font.weight: Font.Medium
                    Layout.fillWidth: true
                    elide: Text.ElideRight
                }

                AbstractButton {
                    id: copyBtn
                    implicitHeight: 22
                    implicitWidth: copyRow.implicitWidth + 12
                    hoverEnabled: true
                    onClicked: root.copyRequested(root.rawText)

                    background: Rectangle {
                        radius: Theme.radiusSm
                        color: copyBtn.hovered ? Theme.bgHover : "transparent"
                    }
                    contentItem: RowLayout {
                        id: copyRow
                        anchors.centerIn: parent
                        spacing: 4
                        LucideIcon {
                            name: "copy"
                            size: 12
                            color: copyBtn.hovered ? Theme.textPrimary : Theme.textSecondary
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: "Copy"
                            color: copyBtn.hovered ? Theme.textPrimary : Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                        }
                    }
                }
            }

            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                height: 1
                color: Theme.borderSubtle
            }
        }

        // Scrollable code content
        Flickable {
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(420, codeText.implicitHeight + 20)
            contentWidth: Math.max(width, codeText.implicitWidth + 24)
            contentHeight: codeText.implicitHeight + 20
            clip: true
            boundsBehavior: Flickable.StopAtBounds

            TextEdit {
                id: codeText
                x: 12
                y: 10
                readOnly: true
                selectByMouse: true
                textFormat: root.htmlBody.length > 0 ? TextEdit.RichText : TextEdit.PlainText
                text: root.htmlBody.length > 0 ? root.htmlBody : root.rawText
                color: Theme.textPrimary
                selectionColor: Theme.accentSoft
                selectedTextColor: Theme.textPrimary
                font.family: Theme.fontMono
                font.pixelSize: 13
            }

            ScrollBar.horizontal: ScrollBar { policy: ScrollBar.AsNeeded }
            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
        }
    }
}
