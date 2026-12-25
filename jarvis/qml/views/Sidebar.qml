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
        deletePopup.sectionId = 0
        deletePopup.chatTitle = title
        deletePopup.open()
    }

    function confirmDeleteSection(sectionId, name) {
        deletePopup.taskId = -1
        deletePopup.sectionId = sectionId
        deletePopup.chatTitle = name
        deletePopup.open()
    }

    // Every change reloads the list, which would otherwise jump back to the top.
    function keepScroll(change) {
        const offset = historyList.contentY - historyList.originY
        change()
        historyList.forceLayout()
        historyList.contentY = historyList.originY + offset
        historyList.returnToBounds()
    }

    function showChatMenu(taskId, title, sectionId) {
        chatMenu.taskId = taskId
        chatMenu.chatTitle = title
        chatMenu.sectionId = sectionId
        chatMenu.popup()
    }

    function showSectionMenu(sectionId, name) {
        sectionMenu.sectionId = sectionId
        sectionMenu.sectionName = name
        sectionMenu.popup()
    }

    // taskId: a chat to put in the new section, or -1
    function newSection(taskId) {
        sectionPopup.edit(0, "", taskId)
    }

    PanelMenu {
        id: chatMenu
        objectName: "chatMenu"

        property int taskId: -1
        property string chatTitle: ""
        property int sectionId: 0

        function moveTo(sectionId) {
            sidebar.keepScroll(() => ChatVM.moveChatToSection(chatMenu.taskId, sectionId))
        }

        Instantiator {
            model: ChatVM.sections
            delegate: PanelMenuItem {
                required property var modelData
                text: modelData.name
                iconName: modelData.sectionId === chatMenu.sectionId ? "check" : "folder"
                onTriggered: chatMenu.moveTo(modelData.sectionId)
            }
            onObjectAdded: (index, object) => chatMenu.insertItem(index, object)
            onObjectRemoved: (index, object) => chatMenu.removeItem(object)
        }
        PanelMenuItem {
            text: "New section\u2026"
            iconName: "plus"
            onTriggered: sidebar.newSection(chatMenu.taskId)
        }
        PanelMenuItem {
            text: "Remove from section"
            iconName: "close"
            enabled: chatMenu.sectionId > 0
            onTriggered: chatMenu.moveTo(0)
        }
        PanelMenuItem {
            text: "Delete chat"
            iconName: "trash"
            textColor: Theme.danger
            onTriggered: sidebar.confirmDelete(chatMenu.taskId, chatMenu.chatTitle)
        }
    }

    PanelMenu {
        id: sectionMenu
        objectName: "sectionMenu"

        property int sectionId: 0
        property string sectionName: ""
        readonly property int place: ChatVM.sections.findIndex(section => section.sectionId === sectionId)

        PanelMenuItem {
            text: "Rename\u2026"
            iconName: "edit"
            onTriggered: sectionPopup.edit(sectionMenu.sectionId, sectionMenu.sectionName, -1)
        }
        PanelMenuItem {
            text: "Move up"
            iconName: "chevron_up"
            enabled: sectionMenu.place > 0
            onTriggered: sidebar.keepScroll(() => ChatVM.shiftSection(sectionMenu.sectionId, -1))
        }
        PanelMenuItem {
            text: "Move down"
            iconName: "chevron_down"
            enabled: sectionMenu.place < ChatVM.sections.length - 1
            onTriggered: sidebar.keepScroll(() => ChatVM.shiftSection(sectionMenu.sectionId, 1))
        }
        PanelMenuItem {
            text: "Delete section"
            iconName: "trash"
            textColor: Theme.danger
            onTriggered: sidebar.confirmDeleteSection(sectionMenu.sectionId, sectionMenu.sectionName)
        }
    }

    Popup {
        id: sectionPopup
        objectName: "sectionPopup"

        property int sectionId: 0 // 0 to make a new section
        property int taskId: -1
        property string error: ""

        function edit(sectionId, name, taskId) {
            sectionPopup.sectionId = sectionId
            sectionPopup.taskId = taskId
            nameField.text = name
            error = ""
            open()
            nameField.forceActiveFocus()
            nameField.selectAll()
        }

        function save() {
            sidebar.keepScroll(() => {
                error = sectionId > 0 ? ChatVM.renameSection(sectionId, nameField.text)
                                      : ChatVM.createSection(nameField.text, taskId)
            })
            if (error.length === 0) close()
        }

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
                text: sectionPopup.sectionId > 0 ? "Rename section" : "New section"
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeTitle
                font.weight: Font.DemiBold
            }
            PanelField {
                id: nameField
                objectName: "sectionNameField"
                Layout.fillWidth: true
                placeholderText: "Section name"
                maximumLength: 60
                onTextEdited: sectionPopup.error = ""
                onAccepted: sectionPopup.save()
            }
            Text {
                textFormat: Text.PlainText
                visible: sectionPopup.error.length > 0
                text: sectionPopup.error
                color: Theme.danger
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
            RowLayout {
                Layout.fillWidth: true
                Layout.topMargin: 4
                spacing: 8

                Item { Layout.fillWidth: true }
                SmallButton {
                    text: "Cancel"
                    onClicked: sectionPopup.close()
                }
                SmallButton {
                    objectName: "saveSectionButton"
                    text: sectionPopup.sectionId > 0 ? "Rename" : "Create"
                    tone: "primary"
                    enabled: nameField.text.trim().length > 0
                    onClicked: sectionPopup.save()
                }
            }
        }
    }

    Popup {
        id: deletePopup
        objectName: "deleteChatPopup"

        property int taskId: -1
        property int sectionId: 0 // set instead of taskId to delete a section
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
                text: deletePopup.sectionId > 0 ? "Delete this section?" : "Delete this chat?"
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeTitle
                font.weight: Font.DemiBold
            }

            Text {
                textFormat: Text.PlainText
                text: "\u201C" + deletePopup.chatTitle + "\u201D will be "
                      + (deletePopup.sectionId > 0 ? "removed. Its chats are kept under Other chats."
                                                   : "permanently deleted. This can't be undone.")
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
                        sidebar.keepScroll(() => {
                            if (deletePopup.sectionId > 0) ChatVM.deleteSection(deletePopup.sectionId)
                            else ChatVM.deleteConversation(deletePopup.taskId)
                        })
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
                objectName: "newSectionButton"
                iconName: "folder"
                buttonSize: 34
                tooltipText: "New section"
                Accessible.name: tooltipText
                onClicked: sidebar.newSection(-1)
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

                readonly property bool isHeading: model.kind === "section"
                // "Other chats" is the rest of the list, not a section the user made.
                readonly property bool isSection: isHeading && model.sectionId > 0

                width: historyList.width
                height: isHeading ? 32 : 46
                radius: Theme.radiusSm
                color: !isHeading && model.taskId === ChatVM.activeTaskId
                       ? Theme.bgSelected
                       : (rowHover.hovered && (!isHeading || isSection) ? Theme.bgHover : "transparent")

                HoverHandler { id: rowHover }

                Behavior on color {
                    ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                }

                RowLayout {
                    visible: rowItem.isHeading
                    anchors.fill: parent
                    anchors.leftMargin: 6
                    anchors.rightMargin: 10
                    spacing: 6

                    LucideIcon {
                        visible: rowItem.isSection
                        name: model.collapsed ? "chevron_right" : "chevron_down"
                        size: 12
                        color: Theme.textMuted
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: model.title
                        color: Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: model.chatCount
                        color: Theme.textMuted
                        font.family: Theme.fontMono
                        font.pixelSize: Theme.fontSizeXs
                    }
                }

                ColumnLayout {
                    visible: !rowItem.isHeading
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: deleteBtn.visible ? 66 : 10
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
                    enabled: !rowItem.isHeading || rowItem.isSection
                    acceptedButtons: Qt.LeftButton | Qt.RightButton
                    cursorShape: Qt.PointingHandCursor
                    onClicked: (mouse) => {
                        if (mouse.button === Qt.RightButton) {
                            if (rowItem.isSection) sidebar.showSectionMenu(model.sectionId, model.title)
                            else sidebar.showChatMenu(model.taskId, model.title, model.sectionId)
                            return
                        }
                        if (rowItem.isSection) {
                            const sectionId = model.sectionId
                            const collapse = !model.collapsed
                            sidebar.keepScroll(() => ChatVM.setSectionCollapsed(sectionId, collapse))
                            return
                        }
                        ChatVM.openConversation(model.taskId)
                        if (sidebar.isOverlay) sidebar.closeRequested()
                    }
                }

                IconButton {
                    objectName: "moveChatButton"
                    anchors.right: deleteBtn.left
                    anchors.verticalCenter: parent.verticalCenter
                    visible: deleteBtn.visible
                    iconName: "folder"
                    iconSize: 14
                    buttonSize: 26
                    tooltipText: "Move to section"
                    Accessible.name: tooltipText
                    onClicked: sidebar.showChatMenu(model.taskId, model.title, model.sectionId)
                }

                IconButton {
                    id: deleteBtn
                    objectName: "deleteChatButton"
                    anchors.right: parent.right
                    anchors.rightMargin: 8
                    anchors.verticalCenter: parent.verticalCenter
                    visible: !rowItem.isHeading && (rowHover.hovered || model.taskId === ChatVM.activeTaskId)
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
