import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0

// Commands and skills that match a message starting with /. The message box moves the selection.
ListView {
    id: menu

    implicitHeight: Math.min(contentHeight, 224)
    clip: true
    boundsBehavior: Flickable.StopAtBounds
    model: ComposerVM.menu
    onModelChanged: currentIndex = 0
    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

    delegate: Rectangle {
        id: item
        required property var modelData
        required property int index
        width: ListView.view.width
        height: 28
        radius: Theme.radiusSm
        color: ListView.isCurrentItem ? Theme.bgSelected : (itemMouse.containsMouse ? Theme.bgHover : "transparent")

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 8
            anchors.rightMargin: 8
            spacing: 10
            Text {
                textFormat: Text.PlainText
                text: "/" + item.modelData.name
                color: Theme.textPrimary
                font.family: Theme.fontMono
                font.pixelSize: Theme.fontSizeSm
            }
            Text {
                textFormat: Text.PlainText
                text: item.modelData.hint
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }
        MouseArea {
            id: itemMouse
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onClicked: ComposerVM.chooseMenuItem(item.index)
        }
    }
}
