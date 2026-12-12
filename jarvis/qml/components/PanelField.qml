import QtQuick
import QtQuick.Controls.Basic
import Jarvis 1.0

// Single-line text field used in the workspace panels.
TextField {
    id: field

    color: Theme.textPrimary
    placeholderTextColor: Theme.textMuted
    selectionColor: Theme.accentSoft
    selectedTextColor: Theme.textPrimary
    font.family: Theme.fontSans
    font.pixelSize: Theme.fontSizeSm
    selectByMouse: true
    background: Rectangle {
        radius: Theme.radiusSm
        color: Theme.bgSidebar
        border.width: 1
        border.color: field.activeFocus ? Theme.accent : Theme.borderSubtle
    }
}
