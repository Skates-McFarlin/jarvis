import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Window {
    id: hud

    visible: OverlayVM.voiceHudVisible
    width: 372
    height: 58
    color: "transparent"
    flags: Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowDoesNotAcceptFocus

    // Position top-center of primary screen
    x: Screen.virtualX + Math.round((Screen.width - width) / 2)
    y: Screen.virtualY + 28

    Rectangle {
        anchors.fill: parent
        radius: Theme.radiusPill
        color: Qt.alpha(Theme.bgElevated, 0.94)
        border.width: 1
        border.color: OverlayVM.voiceState === "listening" ? Theme.accent : Theme.borderStrong

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 14
            anchors.rightMargin: 10
            spacing: 10

            // Live state icon
            Rectangle {
                width: 30
                height: 30
                radius: 15
                color: OverlayVM.voiceState === "listening" ? Theme.accentSoft : Theme.bgHover

                LucideIcon {
                    anchors.centerIn: parent
                    name: "mic"
                    size: 15
                    color: OverlayVM.voiceState === "listening" ? Theme.accent : Theme.textPrimary
                }
            }

            // Live waveform bars
            Row {
                spacing: 3
                Layout.alignment: Qt.AlignVCenter

                Repeater {
                    model: 5
                    delegate: Rectangle {
                        width: 3
                        radius: 2
                        color: Theme.accent
                        anchors.verticalCenter: parent.verticalCenter
                        height: {
                            var base = 6 + (index % 3) * 4
                            var boost = Math.round(OverlayVM.voiceLevel * 18 * ((index === 2) ? 1.0 : 0.7))
                            return Math.min(26, base + boost)
                        }
                        Behavior on height {
                            NumberAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                        }
                    }
                }
            }

            // Status & live transcript
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 1

                Text {
                    textFormat: Text.PlainText
                    text: OverlayVM.voiceStateLabel
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    font.weight: Font.DemiBold
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }

                Text {
                    textFormat: Text.PlainText
                    visible: OverlayVM.voiceTranscript.length > 0
                    text: OverlayVM.voiceTranscript
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
            }

            IconButton {
                visible: OverlayVM.voiceState === "listening"
                iconName: "send"
                iconSize: 13
                buttonSize: 28
                tooltipText: "Finish and send"
                onClicked: OverlayVM.triggerVoiceHud()
            }

            IconButton {
                visible: OverlayVM.voiceState !== "listening"
                iconName: "refresh"
                iconSize: 13
                buttonSize: 28
                tooltipText: "Say the last answer again"
                enabled: OverlayVM.voiceState !== "processing" && OverlayVM.voiceState !== "speaking"
                onClicked: OverlayVM.replayLast()
            }

            IconButton {
                iconName: OverlayVM.voiceMuted ? "volume_off" : "volume_on"
                iconSize: 13
                buttonSize: 28
                tooltipText: OverlayVM.voiceMuted ? "Speak answers" : "Mute spoken answers"
                onClicked: OverlayVM.toggleMute()
            }

            // Barge-in cancel button
            IconButton {
                iconName: "close"
                iconSize: 13
                buttonSize: 28
                tooltipText: "Cancel (barge-in)"
                onClicked: OverlayVM.bargeInCancel()
            }
        }
    }
}
