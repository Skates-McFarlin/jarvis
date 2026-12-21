import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

ColumnLayout {
    spacing: 8

    RowLayout {
        Layout.fillWidth: true
        spacing: 6

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 32
            radius: Theme.radiusSm
            color: Theme.bgElevated
            border.width: 1
            border.color: memSearch.activeFocus ? Theme.accent : Theme.borderSubtle

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 8
                anchors.rightMargin: 8
                spacing: 6
                LucideIcon { name: "search"; size: 13; color: Theme.textMuted }
                TextInput {
                    id: memSearch
                    Layout.fillWidth: true
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    clip: true
                    onTextChanged: WorkspaceVM.setMemoryQuery(text)
                    Text {
                        textFormat: Text.PlainText
                        visible: memSearch.text.length === 0
                        text: "Filter memory..."
                        color: Theme.textMuted
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }
        }

        PillBadge {
            text: "Flagged"
            tone: WorkspaceVM.memoryOnlyFlagged ? "warning" : "neutral"
            clickable: true
            onClicked: WorkspaceVM.setMemoryOnlyFlagged(!WorkspaceVM.memoryOnlyFlagged)
        }
    }

    // Add a fact, or change one picked from the list below
    SmallButton {
        visible: !memEditor.visible
        text: "Add a fact"
        onClicked: memEditor.start("", "")
    }

    Rectangle {
        id: memEditor
        property bool adding: true
        function start(key, value) {
            adding = key.length === 0
            memKey.text = key
            memValue.text = value
            visible = true
            if (adding) memKey.forceActiveFocus()
            else memValue.forceActiveFocus()
        }
        function save() {
            if (WorkspaceVM.saveMemory(memKey.text, memValue.text)) visible = false
        }

        visible: false
        Layout.fillWidth: true
        implicitHeight: memEditCol.implicitHeight + 16
        radius: Theme.radiusSm
        color: Theme.bgElevated
        border.width: 1
        border.color: Theme.borderStrong

        ColumnLayout {
            id: memEditCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: 8
            spacing: 6

            PanelField {
                id: memKey
                Layout.fillWidth: true
                enabled: memEditor.adding
                placeholderText: "Name, such as product.name"
                maximumLength: 64
                onAccepted: memValue.forceActiveFocus()
            }
            PanelField {
                id: memValue
                Layout.fillWidth: true
                placeholderText: "What Jarvis should remember"
                maximumLength: 500
                onAccepted: memEditor.save()
            }
            RowLayout {
                spacing: 6
                SmallButton { text: "Save"; tone: "primary"; onClicked: memEditor.save() }
                SmallButton { text: "Cancel"; onClicked: memEditor.visible = false }
            }
        }
    }

    // Suggested facts wait here until approved; nothing enters a prompt before that.
    Text {
        textFormat: Text.PlainText
        visible: WorkspaceVM.memorySuggestionCount > 0
        text: "Suggested (" + WorkspaceVM.memorySuggestionCount + ") · nothing is saved until you approve it"
        color: Theme.textMuted
        font.family: Theme.fontSans
        font.pixelSize: Theme.fontSizeXs
        elide: Text.ElideRight
        Layout.fillWidth: true
    }

    ListView {
        id: suggestionList
        visible: WorkspaceVM.memorySuggestionCount > 0
        Layout.fillWidth: true
        Layout.preferredHeight: Math.min(contentHeight, 320)
        clip: true
        spacing: 6
        model: WorkspaceVM.memorySuggestions

        delegate: Rectangle {
            id: suggestionCard
            property bool editing: false
            width: ListView.view.width
            height: sugCol.implicitHeight + 16
            radius: Theme.radiusSm
            color: Theme.bgElevated
            border.width: 1
            border.color: Qt.alpha(Theme.warning, 0.5)

            ColumnLayout {
                id: sugCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 8
                spacing: 4

                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        textFormat: Text.PlainText
                        text: modelData.memKey
                        color: Theme.textPrimary
                        font.family: Theme.fontMono
                        font.pixelSize: Theme.fontSizeXs
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    PillBadge {
                        text: modelData.replacesValue.length > 0 ? "replaces" : "new"
                        tone: modelData.replacesValue.length > 0 ? "warning" : "accent"
                    }
                }

                Text {
                    textFormat: Text.PlainText
                    visible: modelData.replacesValue.length > 0
                    text: "− " + (modelData.replacesKey !== modelData.memKey ? modelData.replacesKey + ": " : "") + modelData.replacesValue
                    color: Theme.danger
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    font.strikeout: true
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                Text {
                    textFormat: Text.PlainText
                    visible: (modelData.conflictsText || "").length > 0
                    text: "May contradict " + (modelData.conflictsText || "")
                    color: Theme.warning
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                Text {
                    textFormat: Text.PlainText
                    visible: !suggestionCard.editing
                    text: (modelData.replacesValue.length > 0 ? "+ " : "") + modelData.memValue
                    color: modelData.replacesValue.length > 0 ? Theme.success : Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                TextField {
                    id: sugEdit
                    visible: suggestionCard.editing
                    Layout.fillWidth: true
                    text: modelData.memValue
                    maximumLength: 240
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    selectByMouse: true
                    background: Rectangle {
                        radius: Theme.radiusSm
                        color: Theme.bgSidebar
                        border.width: 1
                        border.color: sugEdit.activeFocus ? Theme.accent : Theme.borderSubtle
                    }
                    onAccepted: WorkspaceVM.acceptMemorySuggestion(modelData.suggestionId, text)
                }

                Text {
                    textFormat: Text.PlainText
                    text: "From " + modelData.provenance + " · “" + modelData.quote + "”"
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideRight
                    maximumLineCount: 2
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                RowLayout {
                    spacing: 6
                    Button {
                        text: "Approve"
                        onClicked: WorkspaceVM.acceptMemorySuggestion(
                            modelData.suggestionId, suggestionCard.editing ? sugEdit.text : "")
                        background: Rectangle { radius: Theme.radiusSm; color: Theme.accent }
                        contentItem: Text {
                            textFormat: Text.PlainText
                            text: parent.text; color: Theme.textOnAccent
                            font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs; font.weight: Font.DemiBold
                            leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                        }
                    }
                    Button {
                        text: suggestionCard.editing ? "Cancel edit" : "Edit"
                        onClicked: {
                            suggestionCard.editing = !suggestionCard.editing
                            sugEdit.text = modelData.memValue
                            if (suggestionCard.editing) sugEdit.forceActiveFocus()
                        }
                        background: Rectangle { radius: Theme.radiusSm; color: "transparent"; border.width: 1; border.color: Theme.borderSubtle }
                        contentItem: Text {
                            textFormat: Text.PlainText
                            text: parent.text; color: Theme.textPrimary
                            font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs
                            leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                        }
                    }
                    Button {
                        text: "Dismiss"
                        onClicked: WorkspaceVM.dismissMemorySuggestion(modelData.suggestionId)
                        background: Rectangle { radius: Theme.radiusSm; color: "transparent"; border.width: 1; border.color: Theme.borderSubtle }
                        contentItem: Text {
                            textFormat: Text.PlainText
                            text: parent.text; color: Theme.danger
                            font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs
                            leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                        }
                    }
                }
            }
        }
    }

    // A new name that may be someone or something Jarvis already knows. Nothing merges until you choose.
    Text {
        textFormat: Text.PlainText
        visible: WorkspaceVM.entityMergeCount > 0
        text: "Same as? (" + WorkspaceVM.entityMergeCount + ") · nothing is merged until you choose"
        color: Theme.textMuted
        font.family: Theme.fontSans
        font.pixelSize: Theme.fontSizeXs
        elide: Text.ElideRight
        Layout.fillWidth: true
    }

    ListView {
        id: mergeList
        visible: WorkspaceVM.entityMergeCount > 0
        Layout.fillWidth: true
        Layout.preferredHeight: Math.min(contentHeight, 240)
        clip: true
        spacing: 6
        model: WorkspaceVM.entityMerges

        delegate: Rectangle {
            width: ListView.view.width
            height: mergeCol.implicitHeight + 16
            radius: Theme.radiusSm
            color: Theme.bgElevated
            border.width: 1
            border.color: Qt.alpha(Theme.accent, 0.5)

            ColumnLayout {
                id: mergeCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 8
                spacing: 4

                Text {
                    textFormat: Text.PlainText
                    text: modelData.entityName + " (" + modelData.entityKind + ") → "
                          + modelData.intoName + " (" + modelData.intoKind + ")"
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    font.weight: Font.DemiBold
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                Text {
                    textFormat: Text.PlainText
                    text: modelData.reason
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                RowLayout {
                    spacing: 6
                    Button {
                        text: "Merge"
                        onClicked: WorkspaceVM.acceptEntityMerge(modelData.mergeId)
                        background: Rectangle { radius: Theme.radiusSm; color: Theme.accent }
                        contentItem: Text {
                            textFormat: Text.PlainText
                            text: parent.text; color: Theme.textOnAccent
                            font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs; font.weight: Font.DemiBold
                            leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                        }
                    }
                    Button {
                        text: "Keep apart"
                        onClicked: WorkspaceVM.dismissEntityMerge(modelData.mergeId)
                        background: Rectangle { radius: Theme.radiusSm; color: "transparent"; border.width: 1; border.color: Theme.borderSubtle }
                        contentItem: Text {
                            textFormat: Text.PlainText
                            text: parent.text; color: Theme.textPrimary
                            font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs
                            leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                        }
                    }
                }
            }
        }
    }

    ListView {
        Layout.fillWidth: true
        Layout.fillHeight: true
        clip: true
        spacing: 6
        model: WorkspaceVM.memoryModel

        delegate: Rectangle {
            id: memRow
            width: ListView.view.width
            height: memCol.implicitHeight + 16
            radius: Theme.radiusSm
            color: Theme.bgElevated
            // Why Jarvis holds this fact: its exact source, from WorkspaceVM.explainMemory.
            property var why: null

            ColumnLayout {
                id: memCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 8
                spacing: 3

                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        textFormat: Text.PlainText
                        text: model.memKey
                        color: Theme.textPrimary
                        font.family: Theme.fontMono
                        font.pixelSize: Theme.fontSizeXs
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    PillBadge {
                        visible: model.flag !== "ok"
                        text: model.flag
                        tone: model.flag === "conflict" ? "danger" : "warning"
                    }
                    IconButton {
                        iconName: "info"
                        iconSize: 12
                        buttonSize: 22
                        tooltipText: memRow.why ? "Hide source" : "Why?"
                        onClicked: memRow.why = memRow.why ? null : WorkspaceVM.explainMemory(model.memKey)
                    }
                    IconButton {
                        iconName: "edit"
                        iconSize: 12
                        buttonSize: 22
                        tooltipText: "Edit"
                        onClicked: memEditor.start(model.memKey, model.memValue)
                    }
                    IconButton {
                        iconName: "trash"
                        iconSize: 12
                        buttonSize: 22
                        tooltipText: "Forget"
                        onClicked: WorkspaceVM.forgetMemory(model.memKey)
                    }
                }

                Text {
                    textFormat: Text.PlainText
                    text: model.memValue
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                Text {
                    textFormat: Text.PlainText
                    visible: memRow.why !== null
                    text: memRow.why ? memRow.why.text : ""
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                RowLayout {
                    visible: memRow.why !== null && (memRow.why.taskId >= 0 || memRow.why.path !== "")
                    spacing: 6
                    SmallButton {
                        visible: memRow.why !== null && memRow.why.taskId >= 0
                        text: "Open chat"
                        onClicked: ChatVM.openConversation(memRow.why.taskId)
                    }
                    SmallButton {
                        visible: memRow.why !== null && memRow.why.path !== ""
                        text: "Open file"
                        onClicked: Qt.openUrlExternally("file:///" + memRow.why.path.replace(/\\/g, "/"))
                    }
                }
            }
        }
    }
}
