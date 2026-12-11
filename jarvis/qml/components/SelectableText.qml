import QtQuick
import QtQuick.Controls.Basic
import Jarvis 1.0

// Read-only text the user can select with the mouse and copy with Ctrl+C or a right-click menu.
TextEdit {
    id: field

    readOnly: true
    selectByMouse: true
    persistentSelection: true
    color: Theme.textPrimary
    selectionColor: Theme.accentSoft
    selectedTextColor: Theme.textPrimary
    font.family: Theme.fontSans
    font.pixelSize: Theme.fontSizeBody
    wrapMode: TextEdit.Wrap

    // Losing focus to another message clears this one, so only one selection shows at a time.
    onActiveFocusChanged: if (!activeFocus) deselect()

    TapHandler {
        acceptedButtons: Qt.RightButton
        onTapped: {
            field.forceActiveFocus()
            textMenu.popup()
        }
    }

    Menu {
        id: textMenu

        MenuItem {
            text: "Copy"
            enabled: field.selectedText.length > 0
            onTriggered: field.copy()
        }
        MenuItem {
            text: "Select all"
            onTriggered: {
                field.forceActiveFocus()
                field.selectAll()
            }
        }
    }
}
