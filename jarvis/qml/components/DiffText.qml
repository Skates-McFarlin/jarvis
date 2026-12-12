import QtQuick
import QtQuick.Controls.Basic
import Jarvis 1.0

// Scrollable text with added and removed diff lines coloured.
Rectangle {
    id: view

    property string text: ""
    property int maximumHeight: 360

    implicitHeight: Math.min(maximumHeight, lines.contentHeight + 12)
    radius: Theme.radiusSm
    color: Theme.bgCanvas
    border.width: 1
    border.color: Theme.borderSubtle

    ListView {
        id: lines
        anchors.fill: parent
        anchors.margins: 6
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        model: view.text.split("\n")
        ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

        delegate: Text {
            textFormat: Text.PlainText
            readonly property bool header: modelData.startsWith("+++") || modelData.startsWith("---") || modelData.startsWith("@@")
            width: ListView.view.width - 8
            text: modelData
            color: header ? Theme.textMuted
                          : (modelData.startsWith("+") ? Theme.success
                          : (modelData.startsWith("-") ? Theme.danger : Theme.textSecondary))
            font.family: Theme.fontMono
            font.pixelSize: Theme.fontSizeXs
            wrapMode: Text.WrapAnywhere
        }
    }
}
