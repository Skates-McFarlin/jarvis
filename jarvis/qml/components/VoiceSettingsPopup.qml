import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0

// Microphone, speaker, sound and "Hey Jarvis" settings.
Popup {
    id: popup

    width: 320
    padding: 10
    focus: true
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutsideParent
    onAboutToShow: OverlayVM.refreshVoiceSettings()

    background: Rectangle {
        radius: Theme.radiusMd
        color: Theme.bgElevated
        border.width: 1
        border.color: Theme.borderStrong
    }

    component SectionLabel: Text {
        textFormat: Text.PlainText
        color: Theme.textMuted
        font.family: Theme.fontSans
        font.pixelSize: Theme.fontSizeXs
        font.weight: Font.DemiBold
        Layout.fillWidth: true
        Layout.leftMargin: 6
        Layout.topMargin: 4
    }

    component Toggle: RowLayout {
        id: toggle
        property string label: ""
        property string note: ""
        property bool on: false
        signal toggled()

        Layout.fillWidth: true
        Layout.leftMargin: 6
        Layout.rightMargin: 6
        spacing: 8

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 0
            Text {
                textFormat: Text.PlainText
                text: toggle.label
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
                Layout.fillWidth: true
            }
            Text {
                textFormat: Text.PlainText
                visible: text.length > 0
                text: toggle.note
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }
        PillBadge {
            text: toggle.on ? "On" : "Off"
            tone: toggle.on ? "accent" : "neutral"
            clickable: true
            onClicked: toggle.toggled()
        }
    }

    contentItem: ColumnLayout {
        spacing: 4

        Toggle {
            label: "Speak answers"
            on: !OverlayVM.voiceMuted
            onToggled: OverlayVM.toggleMute()
        }
        Toggle {
            label: "Listen for “Hey Jarvis”"
            note: OverlayVM.wakeStatus.length > 0 && !OverlayVM.wakeStatus.startsWith("Wake word")
                  ? OverlayVM.wakeStatus : "Keeps the microphone open while on. Turns off when Jarvis closes."
            on: OverlayVM.wakeEnabled
            onToggled: OverlayVM.setWakeEnabled(!OverlayVM.wakeEnabled)
        }

        SectionLabel { visible: OverlayVM.inputDevices.length > 0; text: "Microphone" }
        ListView {
            visible: count > 0
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(contentHeight, 140)
            clip: true
            model: OverlayVM.inputDevices
            delegate: OptionRow {
                width: ListView.view.width
                text: modelData.label
                selected: modelData.selected
                onClicked: OverlayVM.selectVoiceDevice("input", modelData.id)
            }
        }

        SectionLabel { visible: OverlayVM.outputDevices.length > 0; text: "Speaker" }
        ListView {
            visible: count > 0
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(contentHeight, 140)
            clip: true
            model: OverlayVM.outputDevices
            delegate: OptionRow {
                width: ListView.view.width
                text: modelData.label
                selected: modelData.selected
                onClicked: OverlayVM.selectVoiceDevice("output", modelData.id)
            }
        }
    }
}
