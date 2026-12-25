import QtQuick
import QtQuick.Controls.Basic
import Jarvis 1.0

// Popup menu in the window's theme. Fill it with PanelMenuItem.
Menu {
    id: menu

    implicitWidth: 210
    height: Math.min(implicitHeight, 360)
    padding: 4
    margins: 8

    background: Rectangle {
        radius: Theme.radiusSm
        color: Theme.bgElevated
        border.width: 1
        border.color: Theme.borderStrong
    }
}
