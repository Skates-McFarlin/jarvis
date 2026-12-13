import QtQuick
import QtQuick.Controls.Basic
import Jarvis 1.0

// Multi-line text field used in the workspace panels.
TextArea {
    id: area

    textFormat: TextEdit.PlainText
    color: Theme.textPrimary
    placeholderTextColor: Theme.textMuted
    selectionColor: Theme.accentSoft
    selectedTextColor: Theme.textPrimary
    font.family: Theme.fontSans
    font.pixelSize: Theme.fontSizeSm
    selectByMouse: true
    wrapMode: TextEdit.Wrap
    background: Rectangle {
        radius: Theme.radiusSm
        color: Theme.bgSidebar
        border.width: 1
        border.color: area.activeFocus ? Theme.accent : Theme.borderSubtle
    }
}
