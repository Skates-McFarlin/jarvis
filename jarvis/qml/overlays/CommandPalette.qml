import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Item {
    id: overlay

    visible: OverlayVM.paletteOpen
    anchors.fill: parent
    z: 100

    onVisibleChanged: {
        if (visible) {
            queryInput.text = ""
            queryInput.forceActiveFocus()
        }
    }

    // Backdrop dim
    Rectangle {
        anchors.fill: parent
        color: Theme.bgBackdrop
        opacity: overlay.visible ? 1.0 : 0.0
        Behavior on opacity {
            NumberAnimation { duration: Theme.animNormal; easing.type: Easing.OutCubic }
        }

        MouseArea {
            anchors.fill: parent
            onClicked: OverlayVM.closePalette()
        }
    }

    // Centered modal panel
    Rectangle {
        id: modal
        width: Math.min(580, parent.width - 32)
        height: Math.min(440, parent.height - 96)
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.top: parent.top
        anchors.topMargin: Math.max(48, parent.height * 0.12)
        radius: Theme.radiusLg
        color: Theme.bgElevated
        border.width: 1
        border.color: Theme.borderStrong
        clip: true

        ColumnLayout {
            anchors.fill: parent
            spacing: 0

            // Search input header
            RowLayout {
                Layout.fillWidth: true
                Layout.preferredHeight: 48
                Layout.leftMargin: 14
                Layout.rightMargin: 10
                spacing: 10

                LucideIcon {
                    name: "command"
                    size: 16
                    color: Theme.accent
                }

                TextInput {
                    id: queryInput
                    Layout.fillWidth: true
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeBody
                    clip: true
                    selectByMouse: true
                    onTextChanged: OverlayVM.setPaletteQuery(text)
                    Keys.onEscapePressed: OverlayVM.closePalette()
                    Keys.onDownPressed: OverlayVM.movePaletteSelection(1)
                    Keys.onUpPressed: OverlayVM.movePaletteSelection(-1)
                    Keys.onReturnPressed: OverlayVM.executePaletteIndex(OverlayVM.paletteSelectedIndex)

                    Text {
                        textFormat: Text.PlainText
                        visible: queryInput.text.length === 0
                        text: "Type a command, @role, model, or conversation…"
                        color: Theme.textMuted
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeBody
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }

                PillBadge {
                    text: "Esc"
                    monospace: true
                    clickable: true
                    onClicked: OverlayVM.closePalette()
                }
            }

            Rectangle {
                Layout.fillWidth: true
                height: 1
                color: Theme.borderSubtle
            }

            // Results ListView
            ListView {
                id: resultsList
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                topMargin: 6
                bottomMargin: 6
                spacing: 2
                cacheBuffer: 0
                model: OverlayVM.paletteModel
                currentIndex: OverlayVM.paletteSelectedIndex

                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                delegate: Rectangle {
                    width: resultsList.width - 12
                    x: 6
                    height: 44
                    opacity: model.isEnabled === false ? 0.5 : 1
                    radius: Theme.radiusSm
                    color: (index === OverlayVM.paletteSelectedIndex)
                           ? Theme.bgSelected
                           : (itemMouse.containsMouse ? Theme.bgHover : "transparent")

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 10
                        anchors.rightMargin: 10
                        spacing: 10

                        LucideIcon {
                            name: model.iconName || "sparkle"
                            size: 15
                            color: index === OverlayVM.paletteSelectedIndex ? Theme.accent : Theme.textSecondary
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 1
                            Text {
                                textFormat: Text.PlainText
                                text: model.title
                                color: Theme.textPrimary
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeSm
                                font.weight: Font.Medium
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                            Text {
                                textFormat: Text.PlainText
                                text: model.subtitle
                                color: Theme.textMuted
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeXs
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                        }

                        PillBadge {
                            visible: model.category && model.category.length > 0
                            text: model.category
                            tone: "neutral"
                        }

                        Text {
                            textFormat: Text.PlainText
                            visible: model.shortcut && model.shortcut.length > 0
                            text: model.shortcut
                            color: Theme.textMuted
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                        }
                    }

                    MouseArea {
                        id: itemMouse
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: OverlayVM.executePaletteIndex(index)
                    }
                }
            }
        }
    }
}
