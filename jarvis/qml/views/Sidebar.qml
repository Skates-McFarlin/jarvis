import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Rectangle {
    id: sidebar

    property bool isOverlay: false
    signal closeRequested()

    color: Theme.bgSidebar

    function confirmDelete(taskId, title) {
        deletePopup.taskId = taskId
        deletePopup.chatTitle = title
        deletePopup.open()
    }

    Popup {
        id: deletePopup
        objectName: "deleteChatPopup"

        property int taskId: -1
        property string chatTitle: ""

        parent: Overlay.overlay
        anchors.centerIn: parent
        width: 340
        padding: 18
        modal: true
        focus: true
        closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

        background: Rectangle {
            radius: Theme.radiusMd
            color: Theme.bgElevated
            border.width: 1
            border.color: Theme.borderStrong
        }

        contentItem: ColumnLayout {
            spacing: 10

            Text {
                textFormat: Text.PlainText
                text: "Delete this chat?"
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeTitle
                font.weight: Font.DemiBold
            }

            Text {
                textFormat: Text.PlainText
                text: "\u201C" + deletePopup.chatTitle + "\u201D will be permanently deleted. This can't be undone."
                color: Theme.textSecondary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
                wrapMode: Text.Wrap
                maximumLineCount: 5
                Layout.fillWidth: true
            }

            RowLayout {
                Layout.fillWidth: true
                Layout.topMargin: 4
                spacing: 8

                Item { Layout.fillWidth: true }

                Button {
                    id: cancelDeleteBtn
                    text: "Cancel"
                    focus: true
                    implicitHeight: 32
                    leftPadding: 14
                    rightPadding: 14
                    onClicked: deletePopup.close()
                    Keys.onReturnPressed: clicked()
                    background: Rectangle {
                        radius: Theme.radiusSm
                        color: cancelDeleteBtn.hovered ? Theme.bgHover : "transparent"
                        border.width: 1
                        border.color: cancelDeleteBtn.activeFocus ? Theme.accent : Theme.borderStrong
                    }
                    contentItem: Text {
                        textFormat: Text.PlainText
                        text: cancelDeleteBtn.text
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        verticalAlignment: Text.AlignVCenter
                    }
                }

                Button {
                    id: confirmDeleteBtn
                    objectName: "confirmDeleteChatButton"
                    text: "Delete"
                    implicitHeight: 32
                    leftPadding: 14
                    rightPadding: 14
                    onClicked: {
                        deletePopup.close()
                        ChatVM.deleteConversation(deletePopup.taskId)
                    }
                    Keys.onReturnPressed: clicked()
                    background: Rectangle {
                        radius: Theme.radiusSm
                        color: Theme.dangerSoft
                        border.width: confirmDeleteBtn.activeFocus ? 2 : 1
                        border.color: Theme.danger
                    }
                    contentItem: Text {
                        textFormat: Text.PlainText
                        text: confirmDeleteBtn.text
                        color: Theme.danger
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        font.weight: Font.DemiBold
                        verticalAlignment: Text.AlignVCenter
                    }
                }
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // Top row: + New button and optional close icon in overlay mode
        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            AbstractButton {
                id: newBtn
                Layout.fillWidth: true
                implicitHeight: 34
                hoverEnabled: true
                onClicked: {
                    ChatVM.startNewConversation()
                    if (sidebar.isOverlay) sidebar.closeRequested()
                }

                background: Rectangle {
                    radius: Theme.radiusSm
                    color: newBtn.hovered ? Theme.accentHover : Theme.accent
                    Behavior on color {
                        ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                    }
                }

                // The button stretches contentItem to its full width, so centre the row inside it.
                contentItem: Item {
                    implicitWidth: newRow.implicitWidth
                    implicitHeight: newRow.implicitHeight
                    RowLayout {
                        id: newRow
                        anchors.centerIn: parent
                        spacing: 6
                        LucideIcon {
                            Layout.alignment: Qt.AlignVCenter
                            name: "plus"
                            size: 14
                            color: Theme.textOnAccent
                        }
                        Text {
                            textFormat: Text.PlainText
                            Layout.alignment: Qt.AlignVCenter
                            text: "New chat"
                            color: Theme.textOnAccent
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            font.weight: Font.DemiBold
                        }
                    }
                }
            }

            IconButton {
                visible: sidebar.isOverlay
                iconName: "close"
                tooltipText: "Close history"
                onClicked: sidebar.closeRequested()
            }
        }

        // History search bar
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 32
            radius: Theme.radiusSm
            color: Theme.bgElevated
            border.width: 1
            border.color: searchField.activeFocus ? Theme.accent : Theme.borderSubtle

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 8
                anchors.rightMargin: 6
                spacing: 6

                LucideIcon {
                    name: "search"
                    size: 14
                    color: Theme.textMuted
                }

                TextInput {
                    id: searchField
                    Layout.fillWidth: true
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    clip: true
                    selectByMouse: true
                    onTextChanged: ChatVM.setHistoryQuery(text)

                    Text {
                        textFormat: Text.PlainText
                        visible: searchField.text.length === 0
                        text: "Search history..."
                        color: Theme.textMuted
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }

                IconButton {
                    visible: searchField.text.length > 0
                    iconName: "close"
                    iconSize: 12
                    buttonSize: 22
                    onClicked: {
                        searchField.text = ""
                        ChatVM.setHistoryQuery("")
                    }
                }
            }
        }

        // Virtualized History ListView (5,500+ items via HistoryFilterProxyModel)
        ListView {
            id: historyList
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 2
            boundsBehavior: Flickable.StopAtBounds
            model: ChatVM.historyModel

            ScrollBar.vertical: ScrollBar {
                policy: ScrollBar.AsNeeded
            }

            delegate: Rectangle {
                id: rowItem
                width: historyList.width
                height: 46
                radius: Theme.radiusSm
                color: model.taskId === ChatVM.activeTaskId
                       ? Theme.bgSelected
                       : (rowHover.hovered ? Theme.bgHover : "transparent")

                HoverHandler { id: rowHover }

                Behavior on color {
                    ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: deleteBtn.visible ? 40 : 10
                    anchors.topMargin: 6
                    anchors.bottomMargin: 6
                    spacing: 2

                    Text {
                        textFormat: Text.PlainText
                        text: model.title
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        font.weight: model.taskId === ChatVM.activeTaskId ? Font.DemiBold : Font.Normal
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        Rectangle {
                            width: 6
                            height: 6
                            radius: 3
                            color: {
                                if (model.status === "active") return Theme.accent
                                if (model.status === "waiting") return Theme.warning
                                if (model.status === "completed") return Theme.success
                                return Theme.textMuted
                            }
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
                }

                MouseArea {
                    id: rowMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        ChatVM.openConversation(model.taskId)
                        if (sidebar.isOverlay) sidebar.closeRequested()
                    }
                }

                IconButton {
                    id: deleteBtn
                    objectName: "deleteChatButton"
                    anchors.right: parent.right
                    anchors.rightMargin: 8
                    anchors.verticalCenter: parent.verticalCenter
                    visible: rowHover.hovered || model.taskId === ChatVM.activeTaskId
                    iconName: "trash"
                    iconSize: 14
                    buttonSize: 26
                    tooltipText: "Delete chat"
                    Accessible.name: tooltipText
                    onClicked: sidebar.confirmDelete(model.taskId, model.title)
                }
            }

            // Empty state
            Text {
                textFormat: Text.PlainText
                visible: historyList.count === 0
                anchors.centerIn: parent
                text: ChatVM.historyQuery.length > 0 ? "No matching conversations" : "No conversations yet"
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
            }
        }

        // Bottom project & count footer
        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            LucideIcon {
                name: "folder"
                size: 13
                color: Theme.textMuted
            }
            Text {
                textFormat: Text.PlainText
                text: AppState.projectName
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            Text {
                textFormat: Text.PlainText
                text: ChatVM.historyCount + " chats"
                color: Theme.textMuted
                font.family: Theme.fontMono
                font.pixelSize: Theme.fontSizeXs
            }
        }
    }

    // Subtle right hairline
    Rectangle {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.right: parent.right
        width: 1
        color: Theme.borderSubtle
    }
}
