import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0

// Choose which window or monitor to ask about.
Popup {
    id: popup

    width: 320
    padding: 8
    focus: true
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutsideParent
    onAboutToShow: OverlayVM.refreshCaptureChoices()

    background: Rectangle {
        radius: Theme.radiusMd
        color: Theme.bgElevated
        border.width: 1
        border.color: Theme.borderStrong
    }

    contentItem: ColumnLayout {
        spacing: 4

        Text {
            textFormat: Text.PlainText
            text: "Capture and ask. Type a question first, or get a general review."
            color: Theme.textMuted
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeXs
            wrapMode: Text.Wrap
            Layout.fillWidth: true
            Layout.leftMargin: 6
            Layout.rightMargin: 6
        }

        ListView {
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(contentHeight, 300)
            clip: true
            model: OverlayVM.captureChoices
            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
            delegate: OptionRow {
                width: ListView.view.width
                text: modelData.label
                iconName: modelData.icon
                onClicked: {
                    var kind = modelData.kind
                    var target = modelData.target
                    popup.close()
                    OverlayVM.captureScreen(kind, target)
                }
            }
        }
    }
}
